//! BitNet b1.58 ternary forward (BitNet reference, scalar reference).
//!
//! Architecture follows the reference decoder notes: pre-norm RMSNorm,
//! ternary I2_S QKV (f32 activations), half-split RoPE, GQA attention,
//! attn_sub_norm before the output projection, SwiGLU-style FFN with
//! ReLU-squared gate activation and ffn_sub_norm before down
//! projection, tied F16 embedding as LM head. Scalar kernels by
//! design: correctness oracle for the later ternary GEMM stage.

use crate::f16::{f16_lut, f16_to_f32, f32_to_f16};
use crate::gguf::{dequant_i2s, Gguf};
use std::collections::HashMap;
use std::io;
use std::path::Path;
use std::sync::Arc;

fn err(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

#[derive(Debug, Clone)]
pub struct BitNetConfig {
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub vocab: usize,
    pub ctx: usize,
    pub eps: f32,
    pub rope_base: f32,
}

#[derive(Clone, Copy)]
struct MatRef {
    ptr: usize,
    len: usize,
    rows: usize,
    cols: usize,
    scale: f32,
}

impl MatRef {
    fn from_gguf(g: &Gguf, name: &str) -> io::Result<Self> {
        let (info, bytes) = g.tensor_bytes(name)?;
        let cols = info.shape[0] as usize;
        let rows = info.shape[1] as usize;
        let scale = i2s_scale(bytes, rows, cols);
        Ok(Self {
            ptr: bytes.as_ptr() as usize,
            len: bytes.len(),
            rows,
            cols,
            scale,
        })
    }

    #[inline]
    unsafe fn as_slice(&self) -> &[u8] {
        std::slice::from_raw_parts(self.ptr as *const u8, self.len)
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    attn_sub_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_sub_norm: Vec<f32>,
    wq: MatRef,
    wk: MatRef,
    wv: MatRef,
    wo: MatRef,
    wg: MatRef,
    wu: MatRef,
    wd: MatRef,
    wd_col: Option<Vec<u8>>,
}

pub struct BitNetModel {
    pub cfg: BitNetConfig,
    pool: crate::pool::ThreadPool,
    /// Optional Q8_0-layout quantized copy of the tied embedding
    /// head (electron, built at load under ELECTRON_BITNET_HEAD_Q8=1):
    /// halves head bytes streamed per token (656 MB -> ~328 MB).
    head_q8: Option<Vec<u8>>,
    /// Optional Q4_0-layout quantized copy of the tied embedding
    /// head (electron, built at load under ELECTRON_BITNET_HEAD_Q4=1):
    /// quarters head bytes streamed per token (656 MB -> ~164 MB).
    head_q4: Option<Vec<u8>>,
    output_norm: Vec<f32>,
    g: Arc<Gguf>,
    layers: Vec<Layer>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    pub tokenizer: BitNetTokenizer,
}

pub struct BitNetKv {
    k: Vec<f32>,
    v: Vec<f32>,
    max_seq: usize,
}

impl BitNetKv {
    pub fn new(n_layers: usize, max_seq: usize, kv_dim: usize) -> Self {
        Self {
            k: vec![0.0; n_layers * max_seq * kv_dim],
            v: vec![0.0; n_layers * max_seq * kv_dim],
            max_seq,
        }
    }
}

fn rmsnorm_into(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for (o, (xv, wv)) in out.iter_mut().zip(x.iter().zip(w.iter())) {
        *o = xv * wv * inv;
    }
}

fn f16c_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn head_row_dot_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let d = x.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= d {
        let hv = _mm256_cvtph_ps(_mm_loadu_si128(row[i * 2..].as_ptr() as *const __m128i));
        let xv = _mm256_loadu_ps(x[i..].as_ptr());
        acc = _mm256_fmadd_ps(hv, xv, acc);
        i += 8;
    }
    let v = _mm256_add_ps(acc, _mm256_permute2f128_ps::<1>(acc, acc));
    let v = _mm256_add_ps(v, _mm256_permute_ps::<0b01_00_11_10>(v));
    let v = _mm256_add_ps(v, _mm256_permute_ps::<0b10_11_00_01>(v));
    let mut total = _mm256_cvtss_f32(v);
    while i < d {
        total += f16_to_f32(u16::from_le_bytes([row[i * 2], row[i * 2 + 1]])) * x[i];
        i += 1;
    }
    total
}

fn bitnet_sparse_up_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("ELECTRON_BITNET_SPARSE_UP")
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "false" | "no")
        )
    })
}

fn bitnet_sparse_down_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("ELECTRON_BITNET_SPARSE_DOWN")
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "false" | "no")
        )
    })
}

/// Transpose `I2_S` `wd` (`[rows, cols]`, `rows % 128 == 0`, `cols % 128 == 0`)
/// into 128-row-tiled column-major packed bytes `[n_tiles][cols][32]` so
/// `ffn_down` can skip every column with `q_ff[c] == 0` in L1-resident `vpshufb`.
fn build_wd_col(wd: &[u8], rows: usize, cols: usize, pool: &crate::pool::ThreadPool) -> Vec<u8> {
    let n_tiles = rows / 128;
    let row_stride = cols / 4;
    let mut out = vec![0u8; n_tiles * cols * 32];
    let in_u = wd.as_ptr() as usize;
    let out_u = out.as_mut_ptr() as usize;
    pool.parallel_for(n_tiles, &|t0, t1| {
        let src = unsafe { std::slice::from_raw_parts(in_u as *const u8, rows * row_stride) };
        let dst = unsafe { std::slice::from_raw_parts_mut(out_u as *mut u8, n_tiles * cols * 32) };
        for tb in t0..t1 {
            let rb = tb * 128;
            let tile_dst = &mut dst[tb * cols * 32..(tb + 1) * cols * 32];
            for gp_r in 0..32usize {
                let s0 = &src[(rb + gp_r) * row_stride..];
                let s1 = &src[(rb + 32 + gp_r) * row_stride..];
                let s2 = &src[(rb + 64 + gp_r) * row_stride..];
                let s3 = &src[(rb + 96 + gp_r) * row_stride..];
                for bi in 0..(cols / 128) {
                    let b_base = bi * 32;
                    let c_base = bi * 128;
                    for gp_c in 0..32usize {
                        let w0 = s0[b_base + gp_c];
                        let w1 = s1[b_base + gp_c];
                        let w2 = s2[b_base + gp_c];
                        let w3 = s3[b_base + gp_c];
                        let c0 = c_base + gp_c;
                        let c1 = c0 + 32;
                        let c2 = c0 + 64;
                        let c3 = c0 + 96;
                        tile_dst[c0 * 32 + gp_r] =
                            (((w0 >> 6) & 3) << 6) | (((w1 >> 6) & 3) << 4) | (((w2 >> 6) & 3) << 2) | ((w3 >> 6) & 3);
                        tile_dst[c1 * 32 + gp_r] =
                            (((w0 >> 4) & 3) << 6) | (((w1 >> 4) & 3) << 4) | (((w2 >> 4) & 3) << 2) | ((w3 >> 4) & 3);
                        tile_dst[c2 * 32 + gp_r] =
                            (((w0 >> 2) & 3) << 6) | (((w1 >> 2) & 3) << 4) | (((w2 >> 2) & 3) << 2) | ((w3 >> 2) & 3);
                        tile_dst[c3 * 32 + gp_r] =
                            ((w0 & 3) << 6) | ((w1 & 3) << 4) | ((w2 & 3) << 2) | (w3 & 3);
                    }
                }
            }
        }
    });
    out
}

fn head_q8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ELECTRON_BITNET_HEAD_Q8").map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")).unwrap_or(false))
}

fn head_q4_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("ELECTRON_BITNET_HEAD_Q4")
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "false" | "no")
        )
    })
}

/// Parallel Q4_0 quantization of the F16 tied embedding (`18 B / 32 weights`,
/// standard low/high nibble layout, bias -8, scale = amax / 7.0).
fn build_head_q4(g: &Gguf, rows: usize, cols: usize, pool: &crate::pool::ThreadPool) -> io::Result<Vec<u8>> {
    let (_info, f16bytes) = g.tensor_bytes("token_embd.weight")?;
    let bpr = cols / 32;
    let mut out = vec![0u8; rows * bpr * 18];
    let in_usize = f16bytes.as_ptr() as usize;
    let in_len = f16bytes.len();
    let out_usize = out.as_mut_ptr() as usize;
    let out_len = out.len();
    pool.parallel_for(rows, &|r0, r1| {
        let inp = unsafe { std::slice::from_raw_parts(in_usize as *const u8, in_len) };
        let dst = unsafe { std::slice::from_raw_parts_mut(out_usize as *mut u8, out_len) };
        let mut vals = [0.0f32; 32];
        for r in r0..r1 {
            let row = &inp[r * cols * 2..(r + 1) * cols * 2];
            for b in 0..bpr {
                let mut amax = 0.0f32;
                for k in 0..32 {
                    let v = f16_to_f32(u16::from_le_bytes([row[(b * 32 + k) * 2], row[(b * 32 + k) * 2 + 1]]));
                    vals[k] = v;
                    if v.abs() > amax {
                        amax = v.abs();
                    }
                }
                let d = amax / 7.0;
                let ob = (r * bpr + b) * 18;
                dst[ob..ob + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                for k in 0..16 {
                    let q0 = ((vals[k] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                    let q1 = ((vals[k + 16] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                    dst[ob + 2 + k] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                }
            }
        }
    });
    Ok(out)
}

fn bitnet_profile_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ELECTRON_BITNET_PROFILE").map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")).unwrap_or(false))
}

fn bitnet_i2s_old_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ELECTRON_BITNET_I2S_OLD").map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")).unwrap_or(false))
}

fn bitnet_i2s_perten_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !bitnet_i2s_old_env()
            && !matches!(
                std::env::var("ELECTRON_BITNET_I2S_PERTEN")
                    .map(|v| v.trim().to_ascii_lowercase())
                    .as_deref(),
                Ok("0" | "false" | "no")
            )
    })
}

/// Per-tensor symmetric int8 activation quantization (electron 9al,
/// matching BitNet b1.58 `absmax` quantization). Returns `(scale, x_sum)`.
#[inline]
fn quantize_act_per_tensor(x: &[f32], q: &mut Vec<i8>) -> (f32, i32) {
    let n = x.len();
    q.clear();
    q.reserve(n);
    let mut amax = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let scale = amax / 127.0;
    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    let mut sum = 0i32;
    for &v in x {
        let qi = (v * inv).round().clamp(-127.0, 127.0) as i8;
        q.push(qi);
        sum += qi as i32;
    }
    (scale, sum)
}

/// AVX2+FMA f32 dot product (used for BitNet attention `q*k`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let mut s = crate::simd::hsum_ps_avx2(acc);
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

/// AVX2+FMA f32 axpy (`dst[i] += w * src[i]`, used for BitNet attention `w*v`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], w: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let vw = _mm256_set1_ps(w);
    let mut i = 0;
    while i + 8 <= n {
        let vd = _mm256_loadu_ps(dst.as_ptr().add(i));
        let vs = _mm256_loadu_ps(src.as_ptr().add(i));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_fmadd_ps(vw, vs, vd));
        i += 8;
    }
    while i < n {
        dst[i] += w * src[i];
        i += 1;
    }
}

#[inline]
fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for (xv, &wv) in x.iter_mut().zip(w.iter()) {
        *xv = *xv * inv * wv;
    }
}

/// Quantize the F16 tied embedding into Q8_0 block layout in parallel
/// across `pool` (per-32 f16 scales + i8 codes, d = amax/127, clamp [-127, 127]).
fn build_head_q8(g: &Gguf, rows: usize, cols: usize, pool: &crate::pool::ThreadPool) -> io::Result<Vec<u8>> {
    let (_info, f16bytes) = g.tensor_bytes("token_embd.weight")?;
    let bpr = cols / 32;
    let mut out = vec![0u8; rows * bpr * 34];
    let in_usize = f16bytes.as_ptr() as usize;
    let in_len = f16bytes.len();
    let out_usize = out.as_mut_ptr() as usize;
    let out_len = out.len();
    pool.parallel_for(rows, &|r0, r1| {
        let inp = unsafe { std::slice::from_raw_parts(in_usize as *const u8, in_len) };
        let dst = unsafe { std::slice::from_raw_parts_mut(out_usize as *mut u8, out_len) };
        let mut vals = [0.0f32; 32];
        for r in r0..r1 {
            let row = &inp[r * cols * 2..(r + 1) * cols * 2];
            for b in 0..bpr {
                let mut amax = 0.0f32;
                for k in 0..32 {
                    let v = f16_to_f32(u16::from_le_bytes([row[(b * 32 + k) * 2], row[(b * 32 + k) * 2 + 1]]));
                    vals[k] = v;
                    if v.abs() > amax {
                        amax = v.abs();
                    }
                }
                let d = amax / 127.0;
                let ob = (r * bpr + b) * 34;
                dst[ob..ob + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                for k in 0..32 {
                    dst[ob + 2 + k] = (vals[k] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        }
    });
    Ok(out)
}

fn bitnet_scalar_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ELECTRON_BITNET_SCALAR").is_ok())
}

/// AVX2 ternary row dot with quantized activations:
/// per 128-block, extract the four 2-bit code planes from packed
/// bytes (shift+mask into u8 lanes), maddubs/maddwd against the
/// matching quantized activation blocks (exact i32 dots), and
/// apply the correction sum(code*qx) - sum(qx) per 32-block with
/// its activation scale, tensor scale at the end.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn i2s_row_dot_avx2(row: &[u8], scale: f32, qx: &[[i8; 32]], dx: &[f32], block_sums: &[i32]) -> f32 {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mask = _mm256_set1_epi16(0x0303);
    let mut acc = 0.0f32;
    for (bi, blk) in row.chunks_exact(32).enumerate() {
        let packed = _mm256_loadu_si256(blk.as_ptr() as *const __m256i);
        macro_rules! plane {
            ($shift:literal, $p:literal) => {{
                let codes = _mm256_and_si256(_mm256_srli_epi16::<$shift>(packed), mask);
                let qv = _mm256_loadu_si256(qx[bi * 4 + $p].as_ptr() as *const __m256i);
                let dot = crate::simd::hsum_i32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(codes, qv), ones));
                let bidx = bi * 4 + $p;
                acc += dx[bidx] * ((dot - block_sums[bidx]) as f32);
            }};
        }
        plane!(6, 0);
        plane!(4, 1);
        plane!(2, 2);
        plane!(0, 3);
    }
    acc * scale
}

/// Indexed 4-row i16-accumulated I2_S matvec over selected active rows
/// (`ELECTRON_BITNET_SPARSE_UP`), skipping dead `ReLU^2` channels bit-exactly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn i2s_shard_indexed_i16_avx2(
    w_base: *const u8,
    nb: usize,
    combined_scale: f32,
    active: &[u16],
    qx_ptr: *const i8,
    x_sum: i32,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mask = _mm256_set1_epi16(0x0303);
    let stride = nb * 32;
    let n = active.len();
    let mut idx = 0usize;

    while idx + 4 <= n {
        let r0 = active[idx] as usize;
        let r1 = active[idx + 1] as usize;
        let r2 = active[idx + 2] as usize;
        let r3 = active[idx + 3] as usize;
        let mut p0 = w_base.add(r0 * stride);
        let mut p1 = w_base.add(r1 * stride);
        let mut p2 = w_base.add(r2 * stride);
        let mut p3 = w_base.add(r3 * stride);
        let mut i0 = _mm256_setzero_si256();
        let mut i1 = _mm256_setzero_si256();
        let mut i2 = _mm256_setzero_si256();
        let mut i3 = _mm256_setzero_si256();

        let mut bi = 0usize;
        while bi < nb {
            let chunk_end = (bi + 16).min(nb);
            let mut s0 = _mm256_setzero_si256();
            let mut s1 = _mm256_setzero_si256();
            let mut s2 = _mm256_setzero_si256();
            let mut s3 = _mm256_setzero_si256();
            while bi < chunk_end {
                let qp = qx_ptr.add(bi * 128);
                let qv0 = _mm256_loadu_si256(qp as *const __m256i);
                let qv1 = _mm256_loadu_si256(qp.add(32) as *const __m256i);
                let qv2 = _mm256_loadu_si256(qp.add(64) as *const __m256i);
                let qv3 = _mm256_loadu_si256(qp.add(96) as *const __m256i);
                macro_rules! step_i16_idx {
                    ($p:ident, $s:ident) => {{
                        let pk = _mm256_loadu_si256($p as *const __m256i);
                        let t0 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<6>(pk), mask), qv0);
                        let t1 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(pk), mask), qv1);
                        let t2 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<2>(pk), mask), qv2);
                        let t3 = _mm256_maddubs_epi16(_mm256_and_si256(pk, mask), qv3);
                        $s = _mm256_add_epi16($s, _mm256_add_epi16(_mm256_add_epi16(t0, t1), _mm256_add_epi16(t2, t3)));
                        $p = $p.add(32);
                    }};
                }
                step_i16_idx!(p0, s0);
                step_i16_idx!(p1, s1);
                step_i16_idx!(p2, s2);
                step_i16_idx!(p3, s3);
                bi += 1;
            }
            i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(s0, ones));
            i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(s1, ones));
            i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(s2, ones));
            i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(s3, ones));
        }

        *out_ptr.add(r0) = (crate::simd::hsum_i32_avx2(i0) - x_sum) as f32 * combined_scale;
        *out_ptr.add(r1) = (crate::simd::hsum_i32_avx2(i1) - x_sum) as f32 * combined_scale;
        *out_ptr.add(r2) = (crate::simd::hsum_i32_avx2(i2) - x_sum) as f32 * combined_scale;
        *out_ptr.add(r3) = (crate::simd::hsum_i32_avx2(i3) - x_sum) as f32 * combined_scale;
        idx += 4;
    }

    while idx < n {
        let r = active[idx] as usize;
        let mut p = w_base.add(r * stride);
        let mut i0 = _mm256_setzero_si256();
        let mut bi = 0usize;
        while bi < nb {
            let chunk_end = (bi + 16).min(nb);
            let mut s0 = _mm256_setzero_si256();
            while bi < chunk_end {
                let qp = qx_ptr.add(bi * 128);
                let pk = _mm256_loadu_si256(p as *const __m256i);
                let t0 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<6>(pk), mask), _mm256_loadu_si256(qp as *const __m256i));
                let t1 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(pk), mask), _mm256_loadu_si256(qp.add(32) as *const __m256i));
                let t2 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<2>(pk), mask), _mm256_loadu_si256(qp.add(64) as *const __m256i));
                let t3 = _mm256_maddubs_epi16(_mm256_and_si256(pk, mask), _mm256_loadu_si256(qp.add(96) as *const __m256i));
                s0 = _mm256_add_epi16(s0, _mm256_add_epi16(_mm256_add_epi16(t0, t1), _mm256_add_epi16(t2, t3)));
                p = p.add(32);
                bi += 1;
            }
            i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(s0, ones));
        }
        *out_ptr.add(r) = (crate::simd::hsum_i32_avx2(i0) - x_sum) as f32 * combined_scale;
        idx += 1;
    }
}

/// Column-major sparse AVX2 `vpshufb` I2_S kernel for one 128-row tile:
/// touches only active columns `(c, qc)` where `qc != 0`, keeping all 128
/// `i16` accumulators in YMM registers `a0..a7` and flushing to `i32`
/// every <= 128 active columns (`128 * 127 < 32767`). Zero `hsum`, zero muls.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn i2s_wd_col_tile_avx2(
    tile_base: *const u8,
    active: &[(u16, i8)],
    combined_scale: f32,
    out_tile: *mut f32,
) {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi16(0x0303);
    let mut acc_i32 = [0i32; 128];
    let mut ci = 0usize;
    while ci < active.len() {
        let cend = (ci + 128).min(active.len());
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
        let mut a4 = _mm256_setzero_si256();
        let mut a5 = _mm256_setzero_si256();
        let mut a6 = _mm256_setzero_si256();
        let mut a7 = _mm256_setzero_si256();
        for &(col, qc) in &active[ci..cend] {
            let nqc = qc.wrapping_neg();
            let lut_i32 = i32::from_le_bytes([nqc as u8, 0, qc as u8, 0]);
            let v_lut = _mm256_set1_epi32(lut_i32);
            let pk = _mm256_loadu_si256(tile_base.add((col as usize) * 32) as *const __m256i);

            let p0 = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16::<6>(pk), mask));
            let p1 = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16::<4>(pk), mask));
            let p2 = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16::<2>(pk), mask));
            let p3 = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(pk, mask));

            a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p0)));
            a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(p0)));
            a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p1)));
            a3 = _mm256_add_epi16(a3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(p1)));
            a4 = _mm256_add_epi16(a4, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p2)));
            a5 = _mm256_add_epi16(a5, _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(p2)));
            a6 = _mm256_add_epi16(a6, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p3)));
            a7 = _mm256_add_epi16(a7, _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(p3)));
        }
        macro_rules! flush16 {
            ($acc:ident, $off:literal) => {{
                let dst = acc_i32.as_mut_ptr().add($off);
                let lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128($acc));
                let hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>($acc));
                _mm256_storeu_si256(dst as *mut __m256i, _mm256_add_epi32(_mm256_loadu_si256(dst as *const __m256i), lo));
                _mm256_storeu_si256(dst.add(8) as *mut __m256i, _mm256_add_epi32(_mm256_loadu_si256(dst.add(8) as *const __m256i), hi));
            }};
        }
        flush16!(a0, 0);
        flush16!(a1, 16);
        flush16!(a2, 32);
        flush16!(a3, 48);
        flush16!(a4, 64);
        flush16!(a5, 80);
        flush16!(a6, 96);
        flush16!(a7, 112);
        ci = cend;
    }
    let vs = _mm256_set1_ps(combined_scale);
    let mut r = 0usize;
    while r < 128 {
        let iv = _mm256_loadu_si256(acc_i32.as_ptr().add(r) as *const __m256i);
        _mm256_storeu_ps(out_tile.add(r), _mm256_mul_ps(_mm256_cvtepi32_ps(iv), vs));
        r += 8;
    }
}

/// Pure-integer i16-accumulated 4-row AVX2 I2_S ternary shard:
/// Uses per-token `int8` activation quantization (single scale `dx`, matching
/// BitNet b1.58). All 4 planes of each 128-weight block accumulate directly
/// in `i16` (max magnitude `4*2*127 = 1016` per lane per block), flushing to
/// `i32` only every 16 blocks (`16*1016 = 16256 < 32767`, zero overflow!).
/// Zero `cvtepi32_ps`, zero `fmadd_ps`, and zero stack spills inside the loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn i2s_shard4_i16_avx2(
    w_base: *const u8,
    nb: usize,
    combined_scale: f32,
    r0: usize,
    r1: usize,
    qx_ptr: *const i8,
    x_sum: i32,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mask = _mm256_set1_epi16(0x0303);
    let stride = nb * 32;

    let mut r = r0;
    while r + 4 <= r1 {
        let mut p0 = w_base.add(r * stride);
        let mut p1 = w_base.add((r + 1) * stride);
        let mut p2 = w_base.add((r + 2) * stride);
        let mut p3 = w_base.add((r + 3) * stride);
        let mut i0 = _mm256_setzero_si256();
        let mut i1 = _mm256_setzero_si256();
        let mut i2 = _mm256_setzero_si256();
        let mut i3 = _mm256_setzero_si256();

        let mut bi = 0usize;
        while bi < nb {
            let chunk_end = (bi + 16).min(nb);
            let mut s0 = _mm256_setzero_si256();
            let mut s1 = _mm256_setzero_si256();
            let mut s2 = _mm256_setzero_si256();
            let mut s3 = _mm256_setzero_si256();

            while bi < chunk_end {
                let qp = qx_ptr.add(bi * 128);
                let qv0 = _mm256_loadu_si256(qp as *const __m256i);
                let qv1 = _mm256_loadu_si256(qp.add(32) as *const __m256i);
                let qv2 = _mm256_loadu_si256(qp.add(64) as *const __m256i);
                let qv3 = _mm256_loadu_si256(qp.add(96) as *const __m256i);

                macro_rules! step_i16 {
                    ($p:ident, $s:ident) => {{
                        let pk = _mm256_loadu_si256($p as *const __m256i);
                        let t0 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<6>(pk), mask), qv0);
                        let t1 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(pk), mask), qv1);
                        let t2 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<2>(pk), mask), qv2);
                        let t3 = _mm256_maddubs_epi16(_mm256_and_si256(pk, mask), qv3);
                        let sum01 = _mm256_add_epi16(t0, t1);
                        let sum23 = _mm256_add_epi16(t2, t3);
                        $s = _mm256_add_epi16($s, _mm256_add_epi16(sum01, sum23));
                        $p = $p.add(32);
                    }};
                }

                step_i16!(p0, s0);
                step_i16!(p1, s1);
                step_i16!(p2, s2);
                step_i16!(p3, s3);
                bi += 1;
            }
            i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(s0, ones));
            i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(s1, ones));
            i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(s2, ones));
            i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(s3, ones));
        }

        *out_ptr.add(r) = (crate::simd::hsum_i32_avx2(i0) - x_sum) as f32 * combined_scale;
        *out_ptr.add(r + 1) = (crate::simd::hsum_i32_avx2(i1) - x_sum) as f32 * combined_scale;
        *out_ptr.add(r + 2) = (crate::simd::hsum_i32_avx2(i2) - x_sum) as f32 * combined_scale;
        *out_ptr.add(r + 3) = (crate::simd::hsum_i32_avx2(i3) - x_sum) as f32 * combined_scale;
        r += 4;
    }

    while r < r1 {
        let mut p = w_base.add(r * stride);
        let mut i0 = _mm256_setzero_si256();
        let mut bi = 0usize;
        while bi < nb {
            let chunk_end = (bi + 16).min(nb);
            let mut s0 = _mm256_setzero_si256();
            while bi < chunk_end {
                let qp = qx_ptr.add(bi * 128);
                let pk = _mm256_loadu_si256(p as *const __m256i);
                let t0 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<6>(pk), mask), _mm256_loadu_si256(qp as *const __m256i));
                let t1 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(pk), mask), _mm256_loadu_si256(qp.add(32) as *const __m256i));
                let t2 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<2>(pk), mask), _mm256_loadu_si256(qp.add(64) as *const __m256i));
                let t3 = _mm256_maddubs_epi16(_mm256_and_si256(pk, mask), _mm256_loadu_si256(qp.add(96) as *const __m256i));
                s0 = _mm256_add_epi16(s0, _mm256_add_epi16(_mm256_add_epi16(t0, t1), _mm256_add_epi16(t2, t3)));
                p = p.add(32);
                bi += 1;
            }
            i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(s0, ones));
        }
        *out_ptr.add(r) = (crate::simd::hsum_i32_avx2(i0) - x_sum) as f32 * combined_scale;
        r += 1;
    }
}

/// Multi-token i16-accumulated 2-row I2_S matmat tile:
/// Unpacks each 128-weight ternary block once across `TK` (`<= 4`) tokens AND
/// shares the `TK` quantized activation loads across 2 output rows (`r, r+1`),
/// keeping `i16` sums across 16-block chunks inside 16 YMM registers with zero
/// inner-loop spills. Matches `i2s_shard4_i16_avx2` bit-for-bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn i2s_matmat_tile_2row_tk<const TK: usize>(
    w_base: *const u8,
    nb: usize,
    cols: usize,
    scale: f32,
    r0: usize,
    r1: usize,
    q_s: *const i8,
    dx_s: &[f32],
    xs_s: &[i32],
    out_base: *mut f32,
    rows: usize,
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mask = _mm256_set1_epi16(0x0303);
    let stride = nb * 32;
    let mut comb = [0.0f32; 4];
    for t in 0..TK {
        comb[t] = dx_s[t] * scale;
    }

    let mut r = r0;
    while r + 2 <= r1 {
        let mut p0 = w_base.add(r * stride);
        let mut p1 = w_base.add((r + 1) * stride);
        let mut tot0 = [_mm256_setzero_si256(); TK];
        let mut tot1 = [_mm256_setzero_si256(); TK];
        let mut bi = 0usize;
        while bi < nb {
            let chunk_end = (bi + 16).min(nb);
            let mut s0 = [_mm256_setzero_si256(); TK];
            let mut s1 = [_mm256_setzero_si256(); TK];
            while bi < chunk_end {
                let pk0 = _mm256_loadu_si256(p0 as *const __m256i);
                let pk1 = _mm256_loadu_si256(p1 as *const __m256i);
                let a0 = _mm256_and_si256(_mm256_srli_epi16::<6>(pk0), mask);
                let a1 = _mm256_and_si256(_mm256_srli_epi16::<4>(pk0), mask);
                let a2 = _mm256_and_si256(_mm256_srli_epi16::<2>(pk0), mask);
                let a3 = _mm256_and_si256(pk0, mask);
                let b0 = _mm256_and_si256(_mm256_srli_epi16::<6>(pk1), mask);
                let b1 = _mm256_and_si256(_mm256_srli_epi16::<4>(pk1), mask);
                let b2 = _mm256_and_si256(_mm256_srli_epi16::<2>(pk1), mask);
                let b3 = _mm256_and_si256(pk1, mask);
                let b_off = bi * 128;
                for t in 0..TK {
                    let qp = q_s.add(t * cols + b_off);
                    let qv0 = _mm256_loadu_si256(qp as *const __m256i);
                    let qv1 = _mm256_loadu_si256(qp.add(32) as *const __m256i);
                    let qv2 = _mm256_loadu_si256(qp.add(64) as *const __m256i);
                    let qv3 = _mm256_loadu_si256(qp.add(96) as *const __m256i);

                    let u0 = _mm256_maddubs_epi16(a0, qv0);
                    let u1 = _mm256_maddubs_epi16(a1, qv1);
                    let u2 = _mm256_maddubs_epi16(a2, qv2);
                    let u3 = _mm256_maddubs_epi16(a3, qv3);
                    s0[t] = _mm256_add_epi16(s0[t], _mm256_add_epi16(_mm256_add_epi16(u0, u1), _mm256_add_epi16(u2, u3)));

                    let v0 = _mm256_maddubs_epi16(b0, qv0);
                    let v1 = _mm256_maddubs_epi16(b1, qv1);
                    let v2 = _mm256_maddubs_epi16(b2, qv2);
                    let v3 = _mm256_maddubs_epi16(b3, qv3);
                    s1[t] = _mm256_add_epi16(s1[t], _mm256_add_epi16(_mm256_add_epi16(v0, v1), _mm256_add_epi16(v2, v3)));
                }
                p0 = p0.add(32);
                p1 = p1.add(32);
                bi += 1;
            }
            for t in 0..TK {
                tot0[t] = _mm256_add_epi32(tot0[t], _mm256_madd_epi16(s0[t], ones));
                tot1[t] = _mm256_add_epi32(tot1[t], _mm256_madd_epi16(s1[t], ones));
            }
        }
        for t in 0..TK {
            *out_base.add(t * rows + r) = (crate::simd::hsum_i32_avx2(tot0[t]) - xs_s[t]) as f32 * comb[t];
            *out_base.add(t * rows + r + 1) = (crate::simd::hsum_i32_avx2(tot1[t]) - xs_s[t]) as f32 * comb[t];
        }
        r += 2;
    }

    if r < r1 {
        let mut p = w_base.add(r * stride);
        let mut tot = [_mm256_setzero_si256(); TK];
        let mut bi = 0usize;
        while bi < nb {
            let chunk_end = (bi + 16).min(nb);
            let mut s = [_mm256_setzero_si256(); TK];
            while bi < chunk_end {
                let pk = _mm256_loadu_si256(p as *const __m256i);
                let c0 = _mm256_and_si256(_mm256_srli_epi16::<6>(pk), mask);
                let c1 = _mm256_and_si256(_mm256_srli_epi16::<4>(pk), mask);
                let c2 = _mm256_and_si256(_mm256_srli_epi16::<2>(pk), mask);
                let c3 = _mm256_and_si256(pk, mask);
                let b_off = bi * 128;
                for t in 0..TK {
                    let qp = q_s.add(t * cols + b_off);
                    let t0 = _mm256_maddubs_epi16(c0, _mm256_loadu_si256(qp as *const __m256i));
                    let t1 = _mm256_maddubs_epi16(c1, _mm256_loadu_si256(qp.add(32) as *const __m256i));
                    let t2 = _mm256_maddubs_epi16(c2, _mm256_loadu_si256(qp.add(64) as *const __m256i));
                    let t3 = _mm256_maddubs_epi16(c3, _mm256_loadu_si256(qp.add(96) as *const __m256i));
                    s[t] = _mm256_add_epi16(s[t], _mm256_add_epi16(_mm256_add_epi16(t0, t1), _mm256_add_epi16(t2, t3)));
                }
                p = p.add(32);
                bi += 1;
            }
            for t in 0..TK {
                tot[t] = _mm256_add_epi32(tot[t], _mm256_madd_epi16(s[t], ones));
            }
        }
        for t in 0..TK {
            *out_base.add(t * rows + r) = (crate::simd::hsum_i32_avx2(tot[t]) - xs_s[t]) as f32 * comb[t];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn i2s_matmat_tile_i16_avx2(
    w_base: *const u8,
    nb: usize,
    cols: usize,
    scale: f32,
    r0: usize,
    r1: usize,
    t_count: usize,
    q_s: &[i8],
    dx_s: &[f32],
    xs_s: &[i32],
    out_base: *mut f32,
    rows: usize,
) {
    let mut tb = 0usize;
    while tb < t_count {
        let tk = (t_count - tb).min(4);
        let qp = q_s.as_ptr().add(tb * cols);
        let dxs = &dx_s[tb..tb + tk];
        let xss = &xs_s[tb..tb + tk];
        let yb = out_base.add(tb * rows);
        match tk {
            4 => i2s_matmat_tile_2row_tk::<4>(w_base, nb, cols, scale, r0, r1, qp, dxs, xss, yb, rows),
            3 => i2s_matmat_tile_2row_tk::<3>(w_base, nb, cols, scale, r0, r1, qp, dxs, xss, yb, rows),
            2 => i2s_matmat_tile_2row_tk::<2>(w_base, nb, cols, scale, r0, r1, qp, dxs, xss, yb, rows),
            _ => i2s_shard4_i16_avx2(w_base, nb, dxs[0] * scale, r0, r1, qp, xss[0], yb),
        }
        tb += tk;
    }
}

/// 4-row single-hsum AVX2+FMA I2_S ternary shard:
/// Shares each 128-weight activation block across 4 output rows, keeps
/// 8-lane `f32` accumulators across all blocks, hoists the row-independent
/// correction `x_corr = sum_b dx[b] * block_sums[b]` out of the row loop,
/// and runs `hsum_ps_avx2` only ONCE per row (vs 4*nb times in `i2s_row_dot_avx2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn i2s_shard4_fast_avx2(
    w_base: *const u8,
    nb: usize,
    scale: f32,
    r0: usize,
    r1: usize,
    qx: &[[i8; 32]],
    dx: &[f32],
    x_corr: f32,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mask = _mm256_set1_epi16(0x0303);
    let stride = nb * 32;

    let mut r = r0;
    while r + 4 <= r1 {
        let mut p0 = w_base.add(r * stride);
        let mut p1 = w_base.add((r + 1) * stride);
        let mut p2 = w_base.add((r + 2) * stride);
        let mut p3 = w_base.add((r + 3) * stride);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        for bi in 0..nb {
            let b0 = bi * 4;
            let qv0 = _mm256_loadu_si256(qx[b0].as_ptr() as *const __m256i);
            let qv1 = _mm256_loadu_si256(qx[b0 + 1].as_ptr() as *const __m256i);
            let qv2 = _mm256_loadu_si256(qx[b0 + 2].as_ptr() as *const __m256i);
            let qv3 = _mm256_loadu_si256(qx[b0 + 3].as_ptr() as *const __m256i);
            let dx0 = _mm256_set1_ps(dx[b0]);
            let dx1 = _mm256_set1_ps(dx[b0 + 1]);
            let dx2 = _mm256_set1_ps(dx[b0 + 2]);
            let dx3 = _mm256_set1_ps(dx[b0 + 3]);

            macro_rules! step_row {
                ($p:ident, $acc:ident) => {{
                    let pk = _mm256_loadu_si256($p as *const __m256i);
                    let c0 = _mm256_and_si256(_mm256_srli_epi16::<6>(pk), mask);
                    let c1 = _mm256_and_si256(_mm256_srli_epi16::<4>(pk), mask);
                    let c2 = _mm256_and_si256(_mm256_srli_epi16::<2>(pk), mask);
                    let c3 = _mm256_and_si256(pk, mask);
                    let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(c0, qv0), ones);
                    let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(c1, qv1), ones);
                    let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(c2, qv2), ones);
                    let d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(c3, qv3), ones);
                    $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), dx0, $acc);
                    $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), dx1, $acc);
                    $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), dx2, $acc);
                    $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), dx3, $acc);
                    $p = $p.add(32);
                }};
            }

            step_row!(p0, a0);
            step_row!(p1, a1);
            step_row!(p2, a2);
            step_row!(p3, a3);
        }
        *out_ptr.add(r) = (crate::simd::hsum_ps_avx2(a0) - x_corr) * scale;
        *out_ptr.add(r + 1) = (crate::simd::hsum_ps_avx2(a1) - x_corr) * scale;
        *out_ptr.add(r + 2) = (crate::simd::hsum_ps_avx2(a2) - x_corr) * scale;
        *out_ptr.add(r + 3) = (crate::simd::hsum_ps_avx2(a3) - x_corr) * scale;
        r += 4;
    }

    while r < r1 {
        let mut p = w_base.add(r * stride);
        let mut a = _mm256_setzero_ps();
        for bi in 0..nb {
            let b0 = bi * 4;
            let pk = _mm256_loadu_si256(p as *const __m256i);
            let qv0 = _mm256_loadu_si256(qx[b0].as_ptr() as *const __m256i);
            let qv1 = _mm256_loadu_si256(qx[b0 + 1].as_ptr() as *const __m256i);
            let qv2 = _mm256_loadu_si256(qx[b0 + 2].as_ptr() as *const __m256i);
            let qv3 = _mm256_loadu_si256(qx[b0 + 3].as_ptr() as *const __m256i);
            let c0 = _mm256_and_si256(_mm256_srli_epi16::<6>(pk), mask);
            let c1 = _mm256_and_si256(_mm256_srli_epi16::<4>(pk), mask);
            let c2 = _mm256_and_si256(_mm256_srli_epi16::<2>(pk), mask);
            let c3 = _mm256_and_si256(pk, mask);
            let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(c0, qv0), ones);
            let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(c1, qv1), ones);
            let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(c2, qv2), ones);
            let d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(c3, qv3), ones);
            a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(dx[b0]), a);
            a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(dx[b0 + 1]), a);
            a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_set1_ps(dx[b0 + 2]), a);
            a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_set1_ps(dx[b0 + 3]), a);
            p = p.add(32);
        }
        *out_ptr.add(r) = (crate::simd::hsum_ps_avx2(a) - x_corr) * scale;
        r += 1;
    }
}

/// One packed I2_S row dotted with x (scalar reference order).
fn i2s_row_dot(row: &[u8], scale: f32, x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (bi, blk) in row.chunks_exact(32).enumerate() {
        let base = bi * 128;
        for gp in 0..32usize {
            let b = blk[gp];
            acc += (((b >> 6) & 3) as i32 - 1) as f32 * scale * x[base + gp];
            acc += (((b >> 4) & 3) as i32 - 1) as f32 * scale * x[base + gp + 32];
            acc += (((b >> 2) & 3) as i32 - 1) as f32 * scale * x[base + gp + 64];
            acc += ((b & 3) as i32 - 1) as f32 * scale * x[base + gp + 96];
        }
    }
    acc
}

fn i2s_scale(slice: &[u8], rows: usize, cols: usize) -> f32 {
    let p = rows * cols / 4;
    f32::from_le_bytes([slice[p], slice[p + 1], slice[p + 2], slice[p + 3]])
}

/// Scalar ternary matvec straight from packed I2_S bytes (no
/// intermediate dequantized matrix). Accumulation follows packed
/// plane order per 128-block.
fn i2s_matvec(slice: &[u8], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(cols % 128, 0);
    let scale = i2s_scale(slice, rows, cols);
    let row_bytes = cols / 4;
    for r in 0..rows {
        y[r] = i2s_row_dot(&slice[r * row_bytes..(r + 1) * row_bytes], scale, x);
    }
}

fn load_f32(g: &Gguf, name: &str) -> io::Result<Vec<f32>> {
    let (_info, bytes) = g.tensor_bytes(name)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

#[derive(Default)]
pub struct BitNetBatchScratch {
    pub x: Vec<f32>,
    pub xn: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_tmp: Vec<f32>,
    pub attn_normed: Vec<f32>,
    pub ff: Vec<f32>,
    pub ff2: Vec<f32>,
    pub fo: Vec<f32>,
    pub scores: Vec<f32>,
    pub q_all: Vec<i8>,
    pub dx_all: Vec<f32>,
    pub xsum_all: Vec<i32>,
    pub tmp_q: Vec<i8>,
    pub xn_all: Vec<f32>,
    pub head_xd: Vec<f32>,
    pub head_xq: Vec<[i8; 32]>,
    pub head_xb: Vec<f32>,
    pub tmp_d: Vec<f32>,
    pub tmp_xq: Vec<[i8; 32]>,
}

impl BitNetBatchScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

impl BitNetModel {
    pub fn load(path: &Path) -> io::Result<Self> {
        let g = Arc::new(Gguf::open(path)?);
        let arch = g
            .metadata
            .get_str("general.architecture")
            .unwrap_or("bitnet-b1.58")
            .to_string();
        let m = &g.metadata;
        let u = |id: &str, def: u32| -> usize {
            m.get_u32(&format!("{arch}.{id}")).unwrap_or(def) as usize
        };
        let n_embd = u("embedding_length", 2560);
        let n_head = u("attention.head_count", 20);
        let rope_dim = u("rope.dimension_count", 128);
        let cfg = BitNetConfig {
            n_layers: u("block_count", 30),
            n_embd,
            n_ff: u("feed_forward_length", 6912),
            n_head,
            n_kv_head: u("attention.head_count_kv", 5),
            head_dim: n_embd / n_head,
            rope_dim,
            vocab: u("vocab_size", 128256),
            ctx: u("context_length", 4096),
            eps: m
                .get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
                .unwrap_or(1e-5),
            rope_base: m.get_f32(&format!("{arch}.rope.freq_base")).unwrap_or(500000.0),
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            layers.push(Layer {
                attn_norm: load_f32(&g, &format!("blk.{l}.attn_norm.weight"))?,
                attn_sub_norm: load_f32(&g, &format!("blk.{l}.attn_sub_norm.weight"))?,
                ffn_norm: load_f32(&g, &format!("blk.{l}.ffn_norm.weight"))?,
                ffn_sub_norm: load_f32(&g, &format!("blk.{l}.ffn_sub_norm.weight"))?,
                wq: MatRef::from_gguf(&g, &format!("blk.{l}.attn_q.weight"))?,
                wk: MatRef::from_gguf(&g, &format!("blk.{l}.attn_k.weight"))?,
                wv: MatRef::from_gguf(&g, &format!("blk.{l}.attn_v.weight"))?,
                wo: MatRef::from_gguf(&g, &format!("blk.{l}.attn_output.weight"))?,
                wg: MatRef::from_gguf(&g, &format!("blk.{l}.ffn_gate.weight"))?,
                wu: MatRef::from_gguf(&g, &format!("blk.{l}.ffn_up.weight"))?,
                wd: MatRef::from_gguf(&g, &format!("blk.{l}.ffn_down.weight"))?,
                wd_col: None,
            });
        }
        let output_norm = load_f32(&g, "output_norm.weight")?;
        // RoPE tables: [max_seq][rope_dim/2], freq_i = base^(-2i/rope_dim).
        let max_seq = 1024usize;
        let half = cfg.rope_dim / 2;
        let mut cos = vec![0.0f32; max_seq * half];
        let mut sin = vec![0.0f32; max_seq * half];
        for pos in 0..max_seq {
            for i in 0..half {
                let freq = 1.0f32 / cfg.rope_base.powf((2 * i) as f32 / cfg.rope_dim as f32);
                let (s, c) = ((pos as f32) * freq).sin_cos();
                cos[pos * half + i] = c;
                sin[pos * half + i] = s;
            }
        }
        let tokenizer = BitNetTokenizer::load(&g)?;
        let n_threads = std::env::var("ELECTRON_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1 && n <= 32)
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(4));
        let pool = crate::pool::ThreadPool::new(n_threads);
        if bitnet_sparse_down_env() && cfg.n_embd % 128 == 0 && cfg.n_ff % 128 == 0 {
            for layer in &mut layers {
                let wd_slice = unsafe { layer.wd.as_slice() };
                layer.wd_col = Some(build_wd_col(wd_slice, layer.wd.rows, layer.wd.cols, &pool));
            }
        }
        let head_q4 = if !head_q8_enabled() && head_q4_enabled() {
            Some(build_head_q4(&g, cfg.vocab, cfg.n_embd, &pool)?)
        } else {
            None
        };
        let head_q8 = if head_q4.is_none() && head_q8_enabled() {
            Some(build_head_q8(&g, cfg.vocab, cfg.n_embd, &pool)?)
        } else {
            None
        };
        Ok(Self { cfg, pool, head_q8, head_q4, output_norm, g, layers, cos, sin, tokenizer })
    }

    /// Reusable-scratch ternary matvec: zero heap allocs
    /// per call when `xd`/`xq` are reused, hoisted `x_corr` correction,
    /// and 4-row single-`hsum` AVX2 kernel (`ELECTRON_BITNET_I2S_OLD=1`
    /// selects the legacy 1-row `i2s_row_dot_avx2` for paired A/B).
    fn i2s_matvec_ref(
        &self,
        m: MatRef,
        x: &[f32],
        y: &mut [f32],
        xd: &mut Vec<f32>,
        xq: &mut Vec<[i8; 32]>,
        q_pt: &mut Vec<i8>,
    ) {
        let rows = m.rows;
        let cols = m.cols;
        if rows < 64 {
            i2s_matvec(unsafe { m.as_slice() }, rows, cols, x, y);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::has_avx2_fma() && !bitnet_scalar_env() {
                if bitnet_i2s_perten_env() {
                    let (dx_pt, x_sum) = quantize_act_per_tensor(x, q_pt);
                    let w_usize = m.ptr;
                    let y_usize = y.as_mut_ptr() as usize;
                    let q_usize = q_pt.as_ptr() as usize;
                    let nb = cols / 128;
                    let combined = dx_pt * m.scale;
                    self.pool.parallel_for(rows, &|r0, r1| {
                        unsafe {
                            i2s_shard4_i16_avx2(w_usize as *const u8, nb, combined, r0, r1, q_usize as *const i8, x_sum, y_usize as *mut f32);
                        }
                    });
                    return;
                }
                crate::simd::quantize_act_q8(x, xd, xq);
                let w_usize = m.ptr;
                let y_usize = y.as_mut_ptr() as usize;
                let qx_usize = xq.as_ptr() as usize;
                let dx_usize = xd.as_ptr() as usize;
                let nb = cols / 128;
                let scale = m.scale;
                if bitnet_i2s_old_env() {
                    let block_sums: Vec<i32> = xq.iter().map(|b| b.iter().map(|&v| v as i32).sum()).collect();
                    let bs_usize = block_sums.as_ptr() as usize;
                    let row_bytes_q = cols / 4;
                    self.pool.parallel_for(rows, &|r0, r1| {
                        let w = unsafe { std::slice::from_raw_parts(w_usize as *const u8, row_bytes_q * rows) };
                        let qx = unsafe { std::slice::from_raw_parts(qx_usize as *const [i8; 32], xq.len()) };
                        let dx = unsafe { std::slice::from_raw_parts(dx_usize as *const f32, xd.len()) };
                        let bs = unsafe { std::slice::from_raw_parts(bs_usize as *const i32, block_sums.len()) };
                        let yv = unsafe { std::slice::from_raw_parts_mut(y_usize as *mut f32, rows) };
                        for r in r0..r1 {
                            yv[r] = unsafe { i2s_row_dot_avx2(&w[r * row_bytes_q..(r + 1) * row_bytes_q], scale, qx, dx, bs) };
                        }
                    });
                    return;
                }
                let mut x_corr = 0.0f32;
                for (b, d_val) in xq.iter().zip(xd.iter()) {
                    let s: i32 = b.iter().map(|&v| v as i32).sum();
                    x_corr += d_val * (s as f32);
                }
                let n_blk = xq.len();
                self.pool.parallel_for(rows, &|r0, r1| {
                    let qx = unsafe { std::slice::from_raw_parts(qx_usize as *const [i8; 32], n_blk) };
                    let dx = unsafe { std::slice::from_raw_parts(dx_usize as *const f32, n_blk) };
                    unsafe {
                        i2s_shard4_fast_avx2(w_usize as *const u8, nb, scale, r0, r1, qx, dx, x_corr, y_usize as *mut f32);
                    }
                });
                return;
            }
        }
        self.i2s_matvec_mt(unsafe { m.as_slice() }, rows, cols, x, y);
    }

    /// Pool-routed ternary matvec: identical per-row math
    /// to `i2s_matvec`, parallel over rows. Bit-identical outputs.
    fn i2s_matvec_mt(&self, slice: &[u8], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
        if rows < 64 {
            i2s_matvec(slice, rows, cols, x, y);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::has_avx2_fma() && !bitnet_scalar_env() {
                let mut xd: Vec<f32> = Vec::new();
                let mut xq: Vec<[i8; 32]> = Vec::new();
                crate::simd::quantize_act_q8(x, &mut xd, &mut xq);
                let block_sums: Vec<i32> = xq.iter().map(|b| b.iter().map(|&v| v as i32).sum()).collect();
                let scale_q = i2s_scale(slice, rows, cols);
                let row_bytes_q = cols / 4;
                let w_usize = slice.as_ptr() as usize;
                let y_usize = y.as_mut_ptr() as usize;
                let qx_usize = xq.as_ptr() as usize;
                let dx_usize = xd.as_ptr() as usize;
                let bs_usize = block_sums.as_ptr() as usize;
                self.pool.parallel_for(rows, &|r0, r1| {
                    let w = unsafe { std::slice::from_raw_parts(w_usize as *const u8, row_bytes_q * rows) };
                    let qx = unsafe { std::slice::from_raw_parts(qx_usize as *const [i8; 32], xq.len()) };
                    let dx = unsafe { std::slice::from_raw_parts(dx_usize as *const f32, xd.len()) };
                    let bs = unsafe { std::slice::from_raw_parts(bs_usize as *const i32, block_sums.len()) };
                    let yv = unsafe { std::slice::from_raw_parts_mut(y_usize as *mut f32, rows) };
                    for r in r0..r1 {
                        yv[r] = unsafe { i2s_row_dot_avx2(&w[r * row_bytes_q..(r + 1) * row_bytes_q], scale_q, qx, dx, bs) };
                    }
                });
                return;
            }
        }
        let scale = i2s_scale(slice, rows, cols);
        let row_bytes = cols / 4;
        let w_usize = slice.as_ptr() as usize;
        let x_usize = x.as_ptr() as usize;
        let y_usize = y.as_mut_ptr() as usize;
        self.pool.parallel_for(rows, &|r0, r1| {
            let w = unsafe { std::slice::from_raw_parts(w_usize as *const u8, row_bytes * rows) };
            let xv = unsafe { std::slice::from_raw_parts(x_usize as *const f32, cols) };
            let yv = unsafe { std::slice::from_raw_parts_mut(y_usize as *mut f32, rows) };
            for r in r0..r1 {
                yv[r] = i2s_row_dot(&w[r * row_bytes..(r + 1) * row_bytes], scale, xv);
            }
        });
    }

    fn i2s_gate_sparse_up(
        &self,
        wg: MatRef,
        wu: MatRef,
        xn: &[f32],
        ff: &mut [f32],
        ff2: &mut [f32],
        q_pt: &mut Vec<i8>,
        active: &mut Vec<u16>,
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::has_avx2_fma() && !bitnet_scalar_env() && bitnet_i2s_perten_env() {
            let (dx_pt, x_sum) = quantize_act_per_tensor(xn, q_pt);
            let q_u = q_pt.as_ptr() as usize;
            let nb = wg.cols / 128;
            let sg = dx_pt * wg.scale;
            let su = dx_pt * wu.scale;
            let pg = wg.ptr;
            let pu = wu.ptr;
            let yg_u = ff.as_mut_ptr() as usize;
            let yu_u = ff2.as_mut_ptr() as usize;
            self.pool.parallel_for(wg.rows, &|r0, r1| {
                unsafe { i2s_shard4_i16_avx2(pg as *const u8, nb, sg, r0, r1, q_u as *const i8, x_sum, yg_u as *mut f32) };
            });
            active.clear();
            for (r, v) in ff.iter_mut().enumerate() {
                if *v > 0.0 {
                    active.push(r as u16);
                } else {
                    *v = 0.0;
                }
            }
            if !active.is_empty() {
                let act_u = active.as_ptr() as usize;
                let act_n = active.len();
                self.pool.parallel_for(act_n, &|i0, i1| {
                    let sl = unsafe { &std::slice::from_raw_parts(act_u as *const u16, act_n)[i0..i1] };
                    unsafe {
                        i2s_shard_indexed_i16_avx2(pu as *const u8, nb, su, sl, q_u as *const i8, x_sum, yu_u as *mut f32);
                    }
                });
            }
            for &r in active.iter() {
                let ri = r as usize;
                let g = ff[ri];
                ff[ri] = g * g * ff2[ri];
            }
            return;
        }
        self.i2s_matvec_ref(wg, xn, ff, &mut Vec::new(), &mut Vec::new(), q_pt);
        self.i2s_matvec_ref(wu, xn, ff2, &mut Vec::new(), &mut Vec::new(), q_pt);
        for i in 0..ff.len() {
            let g = if ff[i] > 0.0 { ff[i] } else { 0.0 };
            ff[i] = g * g * ff2[i];
        }
    }

    fn i2s_down_sparse_col(
        &self,
        wd: MatRef,
        wd_col: &[u8],
        ff: &[f32],
        fo: &mut [f32],
        q_pt: &mut Vec<i8>,
        active: &mut Vec<(u16, i8)>,
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::has_avx2_fma() && !bitnet_scalar_env() {
            let (dx_pt, _) = quantize_act_per_tensor(ff, q_pt);
            let combined = dx_pt * wd.scale;
            active.clear();
            for (c, &qc) in q_pt.iter().enumerate() {
                if qc != 0 {
                    active.push((c as u16, qc));
                }
            }
            if active.is_empty() {
                fo.fill(0.0);
                return;
            }
            let n_tiles = wd.rows / 128;
            let tile_stride = wd.cols * 32;
            let col_u = wd_col.as_ptr() as usize;
            let act_u = active.as_ptr() as usize;
            let act_n = active.len();
            let fo_u = fo.as_mut_ptr() as usize;
            self.pool.parallel_for(n_tiles, &|t0, t1| {
                let act_s = unsafe { std::slice::from_raw_parts(act_u as *const (u16, i8), act_n) };
                for tb in t0..t1 {
                    unsafe {
                        i2s_wd_col_tile_avx2(
                            (col_u as *const u8).add(tb * tile_stride),
                            act_s,
                            combined,
                            (fo_u as *mut f32).add(tb * 128),
                        );
                    }
                }
            });
            return;
        }
        self.i2s_matvec_ref(wd, ff, fo, &mut Vec::new(), &mut Vec::new(), q_pt);
    }

    /// Fused 2-matrix per-tensor i16 ternary matvec (shares one activation
    /// quant pass AND one pool barrier for FFN `gate` + `up`).
    fn i2s_pair_perten(&self, m0: MatRef, m1: MatRef, x: &[f32], y0: &mut [f32], y1: &mut [f32], q_pt: &mut Vec<i8>) {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::has_avx2_fma() && !bitnet_scalar_env() && bitnet_i2s_perten_env() {
            let (dx_pt, x_sum) = quantize_act_per_tensor(x, q_pt);
            let q_usize = q_pt.as_ptr() as usize;
            let r0_n = m0.rows;
            let total = r0_n + m1.rows;
            let nb = m0.cols / 128;
            let p0 = m0.ptr;
            let p1 = m1.ptr;
            let s0 = dx_pt * m0.scale;
            let s1 = dx_pt * m1.scale;
            let y0_u = y0.as_mut_ptr() as usize;
            let y1_u = y1.as_mut_ptr() as usize;
            self.pool.parallel_for(total, &|a, b| {
                let qp = q_usize as *const i8;
                if a < r0_n {
                    let e = b.min(r0_n);
                    unsafe { i2s_shard4_i16_avx2(p0 as *const u8, nb, s0, a, e, qp, x_sum, y0_u as *mut f32) };
                }
                if b > r0_n {
                    let s = a.saturating_sub(r0_n);
                    let e = b - r0_n;
                    unsafe { i2s_shard4_i16_avx2(p1 as *const u8, nb, s1, s, e, qp, x_sum, y1_u as *mut f32) };
                }
            });
            return;
        }
        let mut xd = Vec::new();
        let mut xq = Vec::new();
        self.i2s_matvec_ref(m0, x, y0, &mut xd, &mut xq, q_pt);
        self.i2s_matvec_ref(m1, x, y1, &mut xd, &mut xq, q_pt);
    }

    /// Fused 3-matrix per-tensor i16 ternary matvec (shares one activation
    /// quant pass AND one pool barrier for `Q`, `K`, `V`).
    #[allow(clippy::too_many_arguments)]
    fn i2s_triple_perten(
        &self,
        m0: MatRef,
        m1: MatRef,
        m2: MatRef,
        x: &[f32],
        y0: &mut [f32],
        y1: &mut [f32],
        y2: &mut [f32],
        q_pt: &mut Vec<i8>,
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::has_avx2_fma() && !bitnet_scalar_env() && bitnet_i2s_perten_env() {
            let (dx_pt, x_sum) = quantize_act_per_tensor(x, q_pt);
            let q_usize = q_pt.as_ptr() as usize;
            let r0_n = m0.rows;
            let r01 = r0_n + m1.rows;
            let total = r01 + m2.rows;
            let nb = m0.cols / 128;
            let (p0, p1, p2) = (m0.ptr, m1.ptr, m2.ptr);
            let (s0, s1, s2) = (dx_pt * m0.scale, dx_pt * m1.scale, dx_pt * m2.scale);
            let (y0_u, y1_u, y2_u) = (y0.as_mut_ptr() as usize, y1.as_mut_ptr() as usize, y2.as_mut_ptr() as usize);
            self.pool.parallel_for(total, &|a, b| {
                let qp = q_usize as *const i8;
                if a < r0_n {
                    unsafe { i2s_shard4_i16_avx2(p0 as *const u8, nb, s0, a, b.min(r0_n), qp, x_sum, y0_u as *mut f32) };
                }
                if b > r0_n && a < r01 {
                    let s = a.saturating_sub(r0_n);
                    let e = (b - r0_n).min(m1.rows);
                    unsafe { i2s_shard4_i16_avx2(p1 as *const u8, nb, s1, s, e, qp, x_sum, y1_u as *mut f32) };
                }
                if b > r01 {
                    let s = a.saturating_sub(r01);
                    let e = b - r01;
                    unsafe { i2s_shard4_i16_avx2(p2 as *const u8, nb, s2, s, e, qp, x_sum, y2_u as *mut f32) };
                }
            });
            return;
        }
        let mut xd = Vec::new();
        let mut xq = Vec::new();
        self.i2s_matvec_ref(m0, x, y0, &mut xd, &mut xq, q_pt);
        self.i2s_matvec_ref(m1, x, y1, &mut xd, &mut xq, q_pt);
        self.i2s_matvec_ref(m2, x, y2, &mut xd, &mut xq, q_pt);
    }

    /// Tied F16 head matvec, pool over vocab rows (per-row math
    /// identical to the sequential loop it replaces).
    fn head_matvec_mt(&self, x: &[f32], logits: &mut [f32]) -> io::Result<()> {
        if let Some(rep) = &self.head_q4 {
            let d = x.len();
            let vocab = logits.len();
            let bpr = d / 32;
            let lut = f16_lut();
            let mut xd: Vec<f32> = Vec::new();
            let mut xq: Vec<[i8; 32]> = Vec::new();
            crate::simd::quantize_act_q8(x, &mut xd, &mut xq);
            let xd_bs8: Vec<f32> = xq
                .iter()
                .zip(xd.iter())
                .map(|(blk, &dx)| dx * 8.0 * (blk.iter().map(|&v| v as i32).sum::<i32>() as f32))
                .collect();
            #[cfg(target_arch = "x86_64")]
            {
                if crate::simd::has_avx2_fma() && !bitnet_scalar_env() {
                    let w_u = rep.as_ptr() as usize;
                    let xq_u = xq.as_ptr() as usize;
                    let xd_u = xd.as_ptr() as usize;
                    let xb_u = xd_bs8.as_ptr() as usize;
                    let y_u = logits.as_mut_ptr() as usize;
                    let lut_u = lut.as_ptr() as usize;
                    self.pool.parallel_for(vocab, &|r0, r1| {
                        let w = unsafe { std::slice::from_raw_parts(w_u as *const u8, vocab * bpr * 18) };
                        let xq_s = unsafe { std::slice::from_raw_parts(xq_u as *const [i8; 32], bpr) };
                        let xd_s = unsafe { std::slice::from_raw_parts(xd_u as *const f32, bpr) };
                        let xb_s = unsafe { std::slice::from_raw_parts(xb_u as *const f32, bpr) };
                        let lut_s = unsafe { &*(lut_u as *const [f32; 65536]) };
                        unsafe {
                            crate::simd::matvec_q4_0_head_fast_avx2(w, bpr, r0, r1, xd_s, xq_s, xb_s, y_u as *mut f32, lut_s);
                        }
                    });
                    return Ok(());
                }
            }
            for r in 0..vocab {
                let mut acc = 0.0f32;
                let row = &rep[r * bpr * 18..(r + 1) * bpr * 18];
                for b in 0..bpr {
                    let bo = b * 18;
                    let dw = lut[u16::from_le_bytes([row[bo], row[bo + 1]]) as usize];
                    let mut idot = 0i32;
                    for k in 0..16 {
                        let byte = row[bo + 2 + k];
                        idot += ((byte & 0x0F) as i32 - 8) * (xq[b][k] as i32);
                        idot += (((byte >> 4) & 0x0F) as i32 - 8) * (xq[b][k + 16] as i32);
                    }
                    acc += (dw * xd[b]) * (idot as f32);
                }
                logits[r] = acc;
            }
            return Ok(());
        }
        if let Some(rep) = &self.head_q8 {
            let d = x.len();
            let vocab = logits.len();
            let bpr = d / 32;
            let lut = f16_lut();
            let mut xd: Vec<f32> = Vec::new();
            let mut xq: Vec<[i8; 32]> = Vec::new();
            crate::simd::quantize_act_q8(x, &mut xd, &mut xq);
            let avx2 = crate::simd::has_avx2_fma();
            let w_usize = rep.as_ptr() as usize;
            let xq_usize = xq.as_ptr() as usize;
            let xd_usize = xd.as_ptr() as usize;
            let y_usize = logits.as_mut_ptr() as usize;
            #[cfg(target_arch = "x86_64")]
            {
                if avx2 && !bitnet_scalar_env() {
                    let lut_usize = lut.as_ptr() as usize;
                    self.pool.parallel_for(vocab, &|r0, r1| {
                        let w = unsafe { std::slice::from_raw_parts(w_usize as *const u8, vocab * bpr * 34) };
                        let xq_s = unsafe { std::slice::from_raw_parts(xq_usize as *const [i8; 32], bpr) };
                        let xd_s = unsafe { std::slice::from_raw_parts(xd_usize as *const f32, bpr) };
                        let lut_s = unsafe { &*(lut_usize as *const [f32; 65536]) };
                        unsafe {
                            crate::simd::matvec_q8_w8a8_head_fast_avx2(
                                w,
                                bpr,
                                r0,
                                r1,
                                xd_s,
                                xq_s,
                                y_usize as *mut f32,
                                lut_s,
                            );
                        }
                    });
                    return Ok(());
                }
            }
            self.pool.parallel_for(vocab, &|r0, r1| {
                let w = unsafe { std::slice::from_raw_parts(w_usize as *const u8, vocab * bpr * 34) };
                let xq_s = unsafe { std::slice::from_raw_parts(xq_usize as *const [i8; 32], bpr) };
                let xd_s = unsafe { std::slice::from_raw_parts(xd_usize as *const f32, bpr) };
                let yv = unsafe { std::slice::from_raw_parts_mut(y_usize as *mut f32, vocab) };
                for r in r0..r1 {
                    let row_off = r * bpr * 34;
                    let mut acc = 0.0f32;
                    for b in 0..bpr {
                        let bo = row_off + b * 34;
                        let dbits = u16::from_le_bytes([w[bo], w[bo + 1]]);
                        let bd = crate::simd::dot_i8_block32(w[bo + 2..].as_ptr() as *const i8, xq_s[b].as_ptr(), avx2);
                        acc += (lut[dbits as usize] * xd_s[b]) * (bd as f32);
                    }
                    yv[r] = acc;
                }
            });
            return Ok(());
        }
        let (_ei, ebytes) = self.g.tensor_bytes("token_embd.weight")?;
        let d = x.len();
        let vocab = logits.len();
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::has_avx2_fma() && f16c_available() && !bitnet_scalar_env() {
                let w_usize = ebytes.as_ptr() as usize;
                let x_usize = x.as_ptr() as usize;
                let y_usize = logits.as_mut_ptr() as usize;
                self.pool.parallel_for(vocab, &|r0, r1| {
                    let w = unsafe { std::slice::from_raw_parts(w_usize as *const u8, vocab * d * 2) };
                    let xv = unsafe { std::slice::from_raw_parts(x_usize as *const f32, d) };
                    let yv = unsafe { std::slice::from_raw_parts_mut(y_usize as *mut f32, vocab) };
                    for r in r0..r1 {
                        yv[r] = unsafe { head_row_dot_avx2(&w[r * d * 2..(r + 1) * d * 2], xv) };
                    }
                });
                return Ok(());
            }
        }
        let w_usize = ebytes.as_ptr() as usize;
        let x_usize = x.as_ptr() as usize;
        let y_usize = logits.as_mut_ptr() as usize;
        self.pool.parallel_for(vocab, &|r0, r1| {
            let w = unsafe { std::slice::from_raw_parts(w_usize as *const u8, vocab * d * 2) };
            let xv = unsafe { std::slice::from_raw_parts(x_usize as *const f32, d) };
            let yv = unsafe { std::slice::from_raw_parts_mut(y_usize as *mut f32, vocab) };
            for r in r0..r1 {
                let row = &w[r * d * 2..(r + 1) * d * 2];
                let mut acc = 0.0f32;
                for (i, c) in row.chunks_exact(2).enumerate() {
                    acc += f16_to_f32(u16::from_le_bytes([c[0], c[1]])) * xv[i];
                }
                yv[r] = acc;
            }
        });
        Ok(())
    }

    pub fn supports_batched_prefill(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::has_avx2_fma() && !bitnet_scalar_env() {
                return true;
            }
        }
        false
    }

    /// Batched ternary matmat over T activation rows:
    /// uses per-tensor symmetric int8 activation quantization and pure
    /// `i16 -> i32` AVX2 accumulation (exact match to `i2s_shard4_i16_avx2`),
    /// sharing each unpacked 128-weight ternary block across up to 4 tokens
    /// inside 64-row cache tiles. Zero per-32-weight `hsum` calls.
    /// Fused multi-matrix batched ternary matmat sharing one activation
    /// quantization pass AND one pool barrier (Core: fuses QKV and gate+up).
    fn i2s_matmat_multi_batched(
        &self,
        mats: &mut [(MatRef, &mut [f32])],
        cols: usize,
        xs: &[f32],
        t_count: usize,
        bs: &mut BitNetBatchScratch,
    ) {
        if t_count == 0 || mats.is_empty() {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::has_avx2_fma() && !bitnet_scalar_env() && bitnet_i2s_perten_env() {
            bs.q_all.resize(t_count * cols, 0);
            bs.dx_all.clear();
            bs.xsum_all.clear();
            bs.dx_all.reserve(t_count);
            bs.xsum_all.reserve(t_count);
            for t in 0..t_count {
                let (dx, xsum) = quantize_act_per_tensor(&xs[t * cols..(t + 1) * cols], &mut bs.tmp_q);
                bs.q_all[t * cols..(t + 1) * cols].copy_from_slice(&bs.tmp_q);
                bs.dx_all.push(dx);
                bs.xsum_all.push(xsum);
            }
            let nb = cols / 128;
            const TILE: usize = 64;
            let mut total_tiles = 0usize;
            let mut tasks: Vec<(usize, f32, usize, usize, usize, usize)> = Vec::with_capacity(mats.len());
            for (m, out) in mats.iter() {
                let n_tiles = m.rows.div_ceil(TILE);
                let t_start = total_tiles;
                total_tiles += n_tiles;
                tasks.push((m.ptr, m.scale, m.rows, t_start, n_tiles, out.as_ptr() as usize));
            }
            let tasks_ref = &tasks;
            let q_s = &bs.q_all[..t_count * cols];
            let dx_s = &bs.dx_all[..t_count];
            let xs_s = &bs.xsum_all[..t_count];
            self.pool.parallel_for(total_tiles, &|g0, g1| {
                for &(w_ptr, scale, rows, t_start, n_tiles, y_u) in tasks_ref {
                    let t_end = t_start + n_tiles;
                    let s0 = g0.max(t_start);
                    let s1 = g1.min(t_end);
                    if s0 >= s1 {
                        continue;
                    }
                    let y_base = y_u as *mut f32;
                    for tile in s0..s1 {
                        let r0 = (tile - t_start) * TILE;
                        let r1 = (r0 + TILE).min(rows);
                        unsafe {
                            i2s_matmat_tile_i16_avx2(
                                w_ptr as *const u8,
                                nb,
                                cols,
                                scale,
                                r0,
                                r1,
                                t_count,
                                q_s,
                                dx_s,
                                xs_s,
                                y_base,
                                rows,
                            );
                        }
                    }
                }
            });
            return;
        }
        for (m, out) in mats.iter_mut() {
            let slice = unsafe { m.as_slice() };
            self.i2s_matmat_batched(slice, m.rows, m.cols, xs, t_count, out);
        }
    }

    fn i2s_matmat_batched_ref(&self, m: MatRef, xs: &[f32], t_count: usize, y: &mut [f32]) {
        let slice = unsafe { m.as_slice() };
        self.i2s_matmat_batched(slice, m.rows, m.cols, xs, t_count, y);
    }

    fn i2s_matmat_batched(&self, slice: &[u8], rows: usize, cols: usize, xs: &[f32], t_count: usize, y: &mut [f32]) {
        if t_count == 0 || rows == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::has_avx2_fma() && !bitnet_scalar_env() && bitnet_i2s_perten_env() {
                let mut q_all: Vec<i8> = vec![0i8; t_count * cols];
                let mut dx_all: Vec<f32> = Vec::with_capacity(t_count);
                let mut xsum_all: Vec<i32> = Vec::with_capacity(t_count);
                let mut tmp_q: Vec<i8> = Vec::new();
                for t in 0..t_count {
                    let (dx, xsum) = quantize_act_per_tensor(&xs[t * cols..(t + 1) * cols], &mut tmp_q);
                    q_all[t * cols..(t + 1) * cols].copy_from_slice(&tmp_q);
                    dx_all.push(dx);
                    xsum_all.push(xsum);
                }
                let scale = i2s_scale(slice, rows, cols);
                let nb = cols / 128;
                let stride = nb * 32;
                let w_usize = slice.as_ptr() as usize;
                let q_usize = q_all.as_ptr() as usize;
                let dx_usize = dx_all.as_ptr() as usize;
                let xs_usize = xsum_all.as_ptr() as usize;
                let y_usize = y.as_mut_ptr() as usize;
                const TILE: usize = 64;
                let tiles = rows.div_ceil(TILE);
                self.pool.parallel_for(tiles, &|t0, t1| {
                    let w = unsafe { std::slice::from_raw_parts(w_usize as *const u8, stride * rows) };
                    let q_s = unsafe { std::slice::from_raw_parts(q_usize as *const i8, t_count * cols) };
                    let dx_s = unsafe { std::slice::from_raw_parts(dx_usize as *const f32, t_count) };
                    let xs_s = unsafe { std::slice::from_raw_parts(xs_usize as *const i32, t_count) };
                    let yv = unsafe { std::slice::from_raw_parts_mut(y_usize as *mut f32, t_count * rows) };
                    for tile in t0..t1 {
                        let r0 = tile * TILE;
                        let r1 = (r0 + TILE).min(rows);
                        unsafe {
                            i2s_matmat_tile_i16_avx2(
                                w.as_ptr(),
                                nb,
                                cols,
                                scale,
                                r0,
                                r1,
                                t_count,
                                q_s,
                                dx_s,
                                xs_s,
                                yv.as_mut_ptr(),
                                rows,
                            );
                        }
                    }
                });
                return;
            }
            if crate::simd::has_avx2_fma() && !bitnet_scalar_env() {
                let bpr = cols / 32;
                let mut xd_all: Vec<f32> = Vec::with_capacity(t_count * bpr);
                let mut xq_all: Vec<[i8; 32]> = Vec::with_capacity(t_count * bpr);
                let mut bs_all: Vec<i32> = Vec::with_capacity(t_count * bpr);
                let mut tmp_d: Vec<f32> = Vec::new();
                let mut tmp_q: Vec<[i8; 32]> = Vec::new();
                for t in 0..t_count {
                    crate::simd::quantize_act_q8(&xs[t * cols..(t + 1) * cols], &mut tmp_d, &mut tmp_q);
                    xd_all.extend_from_slice(&tmp_d);
                    xq_all.extend_from_slice(&tmp_q);
                    for blk in &tmp_q {
                        bs_all.push(blk.iter().map(|&v| v as i32).sum());
                    }
                }
                let scale = i2s_scale(slice, rows, cols);
                let row_bytes = cols / 4;
                let w_usize = slice.as_ptr() as usize;
                let y_usize = y.as_mut_ptr() as usize;
                let qx_usize = xq_all.as_ptr() as usize;
                let dx_usize = xd_all.as_ptr() as usize;
                let bs_usize = bs_all.as_ptr() as usize;
                const TILE: usize = 64;
                let tiles = rows.div_ceil(TILE);
                self.pool.parallel_for(tiles, &|t0, t1| {
                    let w = unsafe { std::slice::from_raw_parts(w_usize as *const u8, row_bytes * rows) };
                    let qx_all = unsafe { std::slice::from_raw_parts(qx_usize as *const [i8; 32], t_count * bpr) };
                    let dx_all = unsafe { std::slice::from_raw_parts(dx_usize as *const f32, t_count * bpr) };
                    let bs_all = unsafe { std::slice::from_raw_parts(bs_usize as *const i32, t_count * bpr) };
                    let yv = unsafe { std::slice::from_raw_parts_mut(y_usize as *mut f32, t_count * rows) };
                    for tile in t0..t1 {
                        let r0 = tile * TILE;
                        let r1 = (r0 + TILE).min(rows);
                        for r in r0..r1 {
                            let row = &w[r * row_bytes..(r + 1) * row_bytes];
                            for t in 0..t_count {
                                yv[t * rows + r] = unsafe {
                                    i2s_row_dot_avx2(
                                        row,
                                        scale,
                                        &qx_all[t * bpr..(t + 1) * bpr],
                                        &dx_all[t * bpr..(t + 1) * bpr],
                                        &bs_all[t * bpr..(t + 1) * bpr],
                                    )
                                };
                            }
                        }
                    }
                });
                return;
            }
        }
        // Scalar/threaded fallback: per-token matvecs.
        for t in 0..t_count {
            self.i2s_matvec_mt(slice, rows, cols, &xs[t * cols..(t + 1) * cols], &mut y[t * rows..(t + 1) * rows]);
        }
    }

    fn rope_apply(&self, x: &mut [f32], pos: usize, n_heads: usize) {
        let hd = self.cfg.head_dim;
        let half = hd / 2;
        let c = &self.cos[pos * half..(pos + 1) * half];
        let s = &self.sin[pos * half..(pos + 1) * half];
        for h in 0..n_heads {
            let p = &mut x[h * hd..(h + 1) * hd];
            for i in 0..half {
                let x1 = p[i];
                let x2 = p[i + half];
                p[i] = x1 * c[i] - x2 * s[i];
                p[i + half] = x2 * c[i] + x1 * s[i];
            }
        }
    }

    /// One scalar forward step. Returns full logits [vocab].
    pub fn forward_token(&self, kv: &mut BitNetKv, token: u32, pos: usize) -> io::Result<Vec<f32>> {
        let prof = bitnet_profile_env();
        let t_all = if prof { Some(std::time::Instant::now()) } else { None };
        let cfg = &self.cfg;
        let d = cfg.n_embd;
        let hd = cfg.head_dim;
        let kv_dim = cfg.n_kv_head * hd;
        let q_dim = cfg.n_head * hd;
        let group = cfg.n_head / cfg.n_kv_head;
        let attn_scale = 1.0 / (hd as f32).sqrt();

        // Embedding lookup (F16 -> f32, no scaling in this arch).
        let (_ei, ebytes) = self.g.tensor_bytes("token_embd.weight")?;
        let erow = &ebytes[token as usize * d * 2..(token as usize + 1) * d * 2];
        let mut x: Vec<f32> = erow
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();

        let mut xn = vec![0.0f32; d];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_tmp = vec![0.0f32; q_dim];
        let mut attn_normed = vec![0.0f32; q_dim];
        let mut ff = vec![0.0f32; cfg.n_ff];
        let mut ff2 = vec![0.0f32; cfg.n_ff];
        let mut fo = vec![0.0f32; d];
        let mut xd: Vec<f32> = Vec::with_capacity(cfg.n_ff / 32);
        let mut xq: Vec<[i8; 32]> = Vec::with_capacity(cfg.n_ff / 32);
        let mut q_pt: Vec<i8> = Vec::with_capacity(cfg.n_ff);
        let mut active_up: Vec<u16> = Vec::with_capacity(cfg.n_ff);
        let mut active_down: Vec<(u16, i8)> = Vec::with_capacity(cfg.n_ff);
        let mut scores = vec![0.0f32; pos + 1];

        let mut qkv_s = 0.0f64;
        let mut attn_s = 0.0f64;
        let mut out_s = 0.0f64;
        let mut ffn_s = 0.0f64;
        let mut norm_s = 0.0f64;
        let mut tp = std::time::Instant::now();

        for (li, layer) in self.layers.iter().enumerate() {
            if prof {
                tp = std::time::Instant::now();
            }
            rmsnorm_into(&mut xn, &x, &layer.attn_norm, cfg.eps);
            if prof {
                norm_s += tp.elapsed().as_secs_f64();
                tp = std::time::Instant::now();
            }
            if bitnet_i2s_perten_env() {
                self.i2s_triple_perten(layer.wq, layer.wk, layer.wv, &xn, &mut q, &mut k, &mut v, &mut q_pt);
            } else {
                self.i2s_matvec_ref(layer.wq, &xn, &mut q, &mut xd, &mut xq, &mut q_pt);
                self.i2s_matvec_ref(layer.wk, &xn, &mut k, &mut xd, &mut xq, &mut q_pt);
                self.i2s_matvec_ref(layer.wv, &xn, &mut v, &mut xd, &mut xq, &mut q_pt);
            }
            if prof {
                qkv_s += tp.elapsed().as_secs_f64();
                tp = std::time::Instant::now();
            }

            self.rope_apply(&mut q, pos, cfg.n_head);
            self.rope_apply(&mut k, pos, cfg.n_kv_head);
            let kbase = (li * kv.max_seq + pos) * kv_dim;
            kv.k[kbase..kbase + kv_dim].copy_from_slice(&k);
            kv.v[kbase..kbase + kv_dim].copy_from_slice(&v);

            let use_avx2_attn = {
                #[cfg(target_arch = "x86_64")]
                { crate::simd::has_avx2_fma() && !bitnet_scalar_env() }
                #[cfg(not(target_arch = "x86_64"))]
                { false }
            };
            attn_tmp.fill(0.0);
            for h in 0..cfg.n_head {
                let kvh = h / group;
                let qh = &q[h * hd..(h + 1) * hd];
                let mut maxs = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let kt = &kv.k[(li * kv.max_seq + t) * kv_dim + kvh * hd..(li * kv.max_seq + t) * kv_dim + (kvh + 1) * hd];
                    let dot = if use_avx2_attn {
                        #[cfg(target_arch = "x86_64")]
                        { unsafe { dot_f32_avx2(qh, kt) } }
                        #[cfg(not(target_arch = "x86_64"))]
                        { 0.0 }
                    } else {
                        qh.iter().zip(kt.iter()).map(|(a, b)| a * b).sum()
                    };
                    let sc = dot * attn_scale;
                    scores[t] = sc;
                    if sc > maxs {
                        maxs = sc;
                    }
                }
                let mut sum = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - maxs).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum;
                let ao = &mut attn_tmp[h * hd..(h + 1) * hd];
                for t in 0..=pos {
                    let w = scores[t] * inv;
                    let vt = &kv.v[(li * kv.max_seq + t) * kv_dim + kvh * hd..(li * kv.max_seq + t) * kv_dim + (kvh + 1) * hd];
                    if use_avx2_attn {
                        #[cfg(target_arch = "x86_64")]
                        unsafe { axpy_f32_avx2(ao, vt, w) };
                    } else {
                        for (o, vv) in ao.iter_mut().zip(vt.iter()) {
                            *o += w * vv;
                        }
                    }
                }
            }
            if prof {
                attn_s += tp.elapsed().as_secs_f64();
                tp = std::time::Instant::now();
            }
            rmsnorm_into(&mut attn_normed, &attn_tmp, &layer.attn_sub_norm, cfg.eps);
            if prof {
                norm_s += tp.elapsed().as_secs_f64();
                tp = std::time::Instant::now();
            }
            self.i2s_matvec_ref(layer.wo, &attn_normed, &mut fo, &mut xd, &mut xq, &mut q_pt);
            for (xv, fv) in x.iter_mut().zip(fo.iter()) {
                *xv += fv;
            }
            if prof {
                out_s += tp.elapsed().as_secs_f64();
                tp = std::time::Instant::now();
            }

            rmsnorm_into(&mut xn, &x, &layer.ffn_norm, cfg.eps);
            if prof {
                norm_s += tp.elapsed().as_secs_f64();
                tp = std::time::Instant::now();
            }
            if bitnet_i2s_perten_env() && bitnet_sparse_up_env() {
                self.i2s_gate_sparse_up(layer.wg, layer.wu, &xn, &mut ff, &mut ff2, &mut q_pt, &mut active_up);
            } else if bitnet_i2s_perten_env() {
                self.i2s_pair_perten(layer.wg, layer.wu, &xn, &mut ff, &mut ff2, &mut q_pt);
                for i in 0..cfg.n_ff {
                    let g = if ff[i] > 0.0 { ff[i] } else { 0.0 };
                    ff[i] = g * g * ff2[i];
                }
            } else {
                self.i2s_matvec_ref(layer.wg, &xn, &mut ff, &mut xd, &mut xq, &mut q_pt);
                self.i2s_matvec_ref(layer.wu, &xn, &mut ff2, &mut xd, &mut xq, &mut q_pt);
                for i in 0..cfg.n_ff {
                    let g = if ff[i] > 0.0 { ff[i] } else { 0.0 };
                    ff[i] = g * g * ff2[i];
                }
            }
            rmsnorm_inplace(&mut ff, &layer.ffn_sub_norm, cfg.eps);
            if prof && std::env::var("ELECTRON_BITNET_SPARSITY").as_deref() == Ok("1") {
                let zeros = ff.iter().filter(|&&v| v == 0.0).count();
                let mut tmp_q = Vec::new();
                let (_, _) = quantize_act_per_tensor(&ff, &mut tmp_q);
                let qzeros = tmp_q.iter().filter(|&&q| q == 0).count();
                if li == 0 || li == 15 || li == 29 {
                    eprintln!(
                        "[bitnet_sparsity] pos={pos} layer={li} f32_zeros={zeros}/{} ({:.1}%) i8_zeros={qzeros}/{} ({:.1}%)",
                        cfg.n_ff,
                        zeros as f64 * 100.0 / cfg.n_ff as f64,
                        cfg.n_ff,
                        qzeros as f64 * 100.0 / cfg.n_ff as f64
                    );
                }
            }
            if let Some(wd_col) = &layer.wd_col {
                if bitnet_i2s_perten_env() {
                    self.i2s_down_sparse_col(layer.wd, wd_col, &ff, &mut fo, &mut q_pt, &mut active_down);
                } else {
                    self.i2s_matvec_ref(layer.wd, &ff, &mut fo, &mut xd, &mut xq, &mut q_pt);
                }
            } else {
                self.i2s_matvec_ref(layer.wd, &ff, &mut fo, &mut xd, &mut xq, &mut q_pt);
            }
            for (xv, fv) in x.iter_mut().zip(fo.iter()) {
                *xv += fv;
            }
            if prof {
                ffn_s += tp.elapsed().as_secs_f64();
            }
        }

        rmsnorm_into(&mut xn, &x, &self.output_norm, cfg.eps);
        let mut logits = vec![0.0f32; cfg.vocab];
        let t_head = if let Some(t0) = t_all {
            let layers_ms = t0.elapsed().as_secs_f64() * 1e3;
            let th = std::time::Instant::now();
            Some((layers_ms, th))
        } else {
            None
        };
        self.head_matvec_mt(&xn, &mut logits)?;
        if let Some((layers_ms, th)) = t_head {
            let head_ms = th.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[bitnet_prof] pos={pos} qkv={:.2} attn={:.2} out={:.2} ffn={:.2} norm={:.2} layers_ms={layers_ms:.2} head_ms={head_ms:.2} total_ms={:.2}",
                qkv_s * 1e3, attn_s * 1e3, out_s * 1e3, ffn_s * 1e3, norm_s * 1e3, layers_ms + head_ms
            );
        }
        Ok(logits)
    }

    /// Layer-wise batched prefill: each chunk of up to
    /// 128 tokens flows through all layers before the next chunk,
    /// streaming each ternary matrix once per chunk. Per-token
    /// math (norms, rope, attention, activations) mirrors
    /// `forward_token` exactly, so logits stay bit-identical.
    /// Returns logits at the last prompt position.
    fn head_matmat_batched(&self, xs: &[f32], t_count: usize, logits_all: &mut [f32], bs: &mut BitNetBatchScratch) -> io::Result<()> {
        let d = self.cfg.n_embd;
        let vocab = self.cfg.vocab;
        if t_count == 0 {
            return Ok(());
        }
        if t_count == 1 {
            return self.head_matvec_mt(&xs[..d], &mut logits_all[..vocab]);
        }
        if let Some(rep) = &self.head_q4 {
            let bpr = d / 32;
            let lut = f16_lut();
            bs.head_xd.clear();
            bs.head_xq.clear();
            bs.head_xb.clear();
            bs.head_xd.reserve(t_count * bpr);
            bs.head_xq.reserve(t_count * bpr);
            bs.head_xb.reserve(t_count * bpr);
            for t in 0..t_count {
                crate::simd::quantize_act_q8(&xs[t * d..(t + 1) * d], &mut bs.tmp_d, &mut bs.tmp_xq);
                bs.head_xd.extend_from_slice(&bs.tmp_d);
                bs.head_xq.extend_from_slice(&bs.tmp_xq);
                for (blk, &dx) in bs.tmp_xq.iter().zip(bs.tmp_d.iter()) {
                    bs.head_xb.push(dx * 8.0 * (blk.iter().map(|&v| v as i32).sum::<i32>() as f32));
                }
            }
            #[cfg(target_arch = "x86_64")]
            if crate::simd::has_avx2_fma() && !bitnet_scalar_env() {
                let w_u = rep.as_ptr() as usize;
                let xq_u = bs.head_xq.as_ptr() as usize;
                let xd_u = bs.head_xd.as_ptr() as usize;
                let xb_u = bs.head_xb.as_ptr() as usize;
                let y_u = logits_all.as_mut_ptr() as usize;
                let lut_u = lut.as_ptr() as usize;
                const TILE: usize = 64;
                let tiles = vocab.div_ceil(TILE);
                self.pool.parallel_for(tiles, &|t0, t1| {
                    let w = unsafe { std::slice::from_raw_parts(w_u as *const u8, vocab * bpr * 18) };
                    let xq_s = unsafe { std::slice::from_raw_parts(xq_u as *const [i8; 32], t_count * bpr) };
                    let xd_s = unsafe { std::slice::from_raw_parts(xd_u as *const f32, t_count * bpr) };
                    let xb_s = unsafe { std::slice::from_raw_parts(xb_u as *const f32, t_count * bpr) };
                    let lut_s = unsafe { &*(lut_u as *const [f32; 65536]) };
                    let base = y_u as *mut f32;
                    for tile in t0..t1 {
                        let r0 = tile * TILE;
                        let r1 = (r0 + TILE).min(vocab);
                        for t in 0..t_count {
                            unsafe {
                                crate::simd::matvec_q4_0_head_fast_avx2(
                                    w,
                                    bpr,
                                    r0,
                                    r1,
                                    &xd_s[t * bpr..(t + 1) * bpr],
                                    &xq_s[t * bpr..(t + 1) * bpr],
                                    &xb_s[t * bpr..(t + 1) * bpr],
                                    base.add(t * vocab),
                                    lut_s,
                                );
                            }
                        }
                    }
                });
                return Ok(());
            }
        }
        for t in 0..t_count {
            self.head_matvec_mt(&xs[t * d..(t + 1) * d], &mut logits_all[t * vocab..(t + 1) * vocab])?;
        }
        Ok(())
    }

    pub fn forward_prompt_batched(&self, kv: &mut BitNetKv, token_ids: &[u32], start_pos: usize) -> io::Result<Vec<f32>> {
        let mut bs = BitNetBatchScratch::new();
        self.forward_prompt_batched_inner(kv, token_ids, start_pos, false, &mut bs)
    }

    /// Run a speculative verification batch of `<= 128` tokens (`start_pos..`),
    /// returning concatenated `[token_ids.len() * vocab]` logits so all candidate
    /// positions verify in one weight stream pass.
    pub fn forward_verify_batch(&self, kv: &mut BitNetKv, token_ids: &[u32], start_pos: usize) -> io::Result<Vec<f32>> {
        let mut bs = BitNetBatchScratch::new();
        self.forward_prompt_batched_inner(kv, token_ids, start_pos, true, &mut bs)
    }

    /// Zero-alloc variant of `forward_verify_batch` reusing caller scratch buffers.
    pub fn forward_verify_batch_with_scratch(
        &self,
        kv: &mut BitNetKv,
        token_ids: &[u32],
        start_pos: usize,
        bs: &mut BitNetBatchScratch,
    ) -> io::Result<Vec<f32>> {
        self.forward_prompt_batched_inner(kv, token_ids, start_pos, true, bs)
    }

    fn forward_prompt_batched_inner(
        &self,
        kv: &mut BitNetKv,
        token_ids: &[u32],
        start_pos: usize,
        all_logits: bool,
        bs: &mut BitNetBatchScratch,
    ) -> io::Result<Vec<f32>> {
        const CHUNK: usize = 128;
        let prof = bitnet_profile_env();
        let t_start = if prof { Some(std::time::Instant::now()) } else { None };
        let cfg = &self.cfg;
        let d = cfg.n_embd;
        let hd = cfg.head_dim;
        let kv_dim = cfg.n_kv_head * hd;
        let q_dim = cfg.n_head * hd;
        let group = cfg.n_head / cfg.n_kv_head;
        let attn_scale = 1.0 / (hd as f32).sqrt();
        let output_norm = &self.output_norm;
        let (_ei, ebytes) = self.g.tensor_bytes("token_embd.weight")?;
        let use_avx2_attn = {
            #[cfg(target_arch = "x86_64")]
            { crate::simd::has_avx2_fma() && !bitnet_scalar_env() }
            #[cfg(not(target_arch = "x86_64"))]
            { false }
        };

        let alloc_t = token_ids.len().min(CHUNK).max(1);
        if bs.x.len() < alloc_t * d { bs.x.resize(alloc_t * d, 0.0); }
        if bs.xn.len() < alloc_t * d { bs.xn.resize(alloc_t * d, 0.0); }
        if bs.q.len() < alloc_t * q_dim { bs.q.resize(alloc_t * q_dim, 0.0); }
        if bs.k.len() < alloc_t * kv_dim { bs.k.resize(alloc_t * kv_dim, 0.0); }
        if bs.v.len() < alloc_t * kv_dim { bs.v.resize(alloc_t * kv_dim, 0.0); }
        if bs.attn_tmp.len() < alloc_t * q_dim { bs.attn_tmp.resize(alloc_t * q_dim, 0.0); }
        if bs.attn_normed.len() < alloc_t * q_dim { bs.attn_normed.resize(alloc_t * q_dim, 0.0); }
        if bs.ff.len() < alloc_t * cfg.n_ff { bs.ff.resize(alloc_t * cfg.n_ff, 0.0); }
        if bs.ff2.len() < alloc_t * cfg.n_ff { bs.ff2.resize(alloc_t * cfg.n_ff, 0.0); }
        if bs.fo.len() < alloc_t * d { bs.fo.resize(alloc_t * d, 0.0); }
        if bs.scores.len() < start_pos + token_ids.len() { bs.scores.resize(start_pos + token_ids.len(), 0.0); }

        let mut chunk_start = 0usize;
        while chunk_start < token_ids.len() {
            let t_count = (token_ids.len() - chunk_start).min(CHUNK);
            for t in 0..t_count {
                let tok = token_ids[chunk_start + t] as usize;
                let erow = &ebytes[tok * d * 2..(tok + 1) * d * 2];
                for (i, c) in erow.chunks_exact(2).enumerate() {
                    bs.x[t * d + i] = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }

            for (li, layer) in self.layers.iter().enumerate() {
                for t in 0..t_count {
                    rmsnorm_into(&mut bs.xn[t * d..(t + 1) * d], &bs.x[t * d..(t + 1) * d], &layer.attn_norm, cfg.eps);
                }
                {
                    let (q_s, k_s, v_s, xn_s) = (
                        &mut bs.q[..t_count * q_dim],
                        &mut bs.k[..t_count * kv_dim],
                        &mut bs.v[..t_count * kv_dim],
                        &bs.xn[..t_count * d],
                    );
                    let mut tmp_bs = BitNetBatchScratch {
                        q_all: std::mem::take(&mut bs.q_all),
                        dx_all: std::mem::take(&mut bs.dx_all),
                        xsum_all: std::mem::take(&mut bs.xsum_all),
                        tmp_q: std::mem::take(&mut bs.tmp_q),
                        ..Default::default()
                    };
                    self.i2s_matmat_multi_batched(
                        &mut [(layer.wq, q_s), (layer.wk, k_s), (layer.wv, v_s)],
                        d,
                        xn_s,
                        t_count,
                        &mut tmp_bs,
                    );
                    bs.q_all = tmp_bs.q_all;
                    bs.dx_all = tmp_bs.dx_all;
                    bs.xsum_all = tmp_bs.xsum_all;
                    bs.tmp_q = tmp_bs.tmp_q;
                }

                for t in 0..t_count {
                    let pos = start_pos + chunk_start + t;
                    self.rope_apply(&mut bs.q[t * q_dim..(t + 1) * q_dim], pos, cfg.n_head);
                    self.rope_apply(&mut bs.k[t * kv_dim..(t + 1) * kv_dim], pos, cfg.n_kv_head);
                    let kbase = (li * kv.max_seq + pos) * kv_dim;
                    kv.k[kbase..kbase + kv_dim].copy_from_slice(&bs.k[t * kv_dim..(t + 1) * kv_dim]);
                    kv.v[kbase..kbase + kv_dim].copy_from_slice(&bs.v[t * kv_dim..(t + 1) * kv_dim]);
                    bs.attn_tmp[t * q_dim..(t + 1) * q_dim].fill(0.0);
                    for h in 0..cfg.n_head {
                        let kvh = h / group;
                        let qh = &bs.q[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                        let mut maxs = f32::NEG_INFINITY;
                        for tt in 0..=pos {
                            let kt = &kv.k[(li * kv.max_seq + tt) * kv_dim + kvh * hd..(li * kv.max_seq + tt) * kv_dim + (kvh + 1) * hd];
                            let dot = if use_avx2_attn {
                                #[cfg(target_arch = "x86_64")]
                                { unsafe { dot_f32_avx2(qh, kt) } }
                                #[cfg(not(target_arch = "x86_64"))]
                                { 0.0 }
                            } else {
                                qh.iter().zip(kt.iter()).map(|(a, b)| a * b).sum()
                            };
                            let sc = dot * attn_scale;
                            bs.scores[tt] = sc;
                            if sc > maxs {
                                maxs = sc;
                            }
                        }
                        let mut sum = 0.0f32;
                        for s in bs.scores[..=pos].iter_mut() {
                            *s = (*s - maxs).exp();
                            sum += *s;
                        }
                        let inv = 1.0 / sum;
                        let ao = &mut bs.attn_tmp[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                        for tt in 0..=pos {
                            let w = bs.scores[tt] * inv;
                            let vt = &kv.v[(li * kv.max_seq + tt) * kv_dim + kvh * hd..(li * kv.max_seq + tt) * kv_dim + (kvh + 1) * hd];
                            if use_avx2_attn {
                                #[cfg(target_arch = "x86_64")]
                                unsafe { axpy_f32_avx2(ao, vt, w) };
                            } else {
                                for (o, vv) in ao.iter_mut().zip(vt.iter()) {
                                    *o += w * vv;
                                }
                            }
                        }
                    }
                }
                for t in 0..t_count {
                    rmsnorm_into(
                        &mut bs.attn_normed[t * q_dim..(t + 1) * q_dim],
                        &bs.attn_tmp[t * q_dim..(t + 1) * q_dim],
                        &layer.attn_sub_norm,
                        cfg.eps,
                    );
                }
                self.i2s_matmat_batched_ref(layer.wo, &bs.attn_normed[..t_count * q_dim], t_count, &mut bs.fo[..t_count * d]);
                for t in 0..t_count {
                    for i in 0..d {
                        bs.x[t * d + i] += bs.fo[t * d + i];
                    }
                }

                for t in 0..t_count {
                    rmsnorm_into(&mut bs.xn[t * d..(t + 1) * d], &bs.x[t * d..(t + 1) * d], &layer.ffn_norm, cfg.eps);
                }
                {
                    let (ff_s, ff2_s, xn_s) = (
                        &mut bs.ff[..t_count * cfg.n_ff],
                        &mut bs.ff2[..t_count * cfg.n_ff],
                        &bs.xn[..t_count * d],
                    );
                    let mut tmp_bs = BitNetBatchScratch {
                        q_all: std::mem::take(&mut bs.q_all),
                        dx_all: std::mem::take(&mut bs.dx_all),
                        xsum_all: std::mem::take(&mut bs.xsum_all),
                        tmp_q: std::mem::take(&mut bs.tmp_q),
                        ..Default::default()
                    };
                    self.i2s_matmat_multi_batched(
                        &mut [(layer.wg, ff_s), (layer.wu, ff2_s)],
                        d,
                        xn_s,
                        t_count,
                        &mut tmp_bs,
                    );
                    bs.q_all = tmp_bs.q_all;
                    bs.dx_all = tmp_bs.dx_all;
                    bs.xsum_all = tmp_bs.xsum_all;
                    bs.tmp_q = tmp_bs.tmp_q;
                }
                for idx in 0..t_count * cfg.n_ff {
                    let g = if bs.ff[idx] > 0.0 { bs.ff[idx] } else { 0.0 };
                    bs.ff[idx] = g * g * bs.ff2[idx];
                }
                for t in 0..t_count {
                    rmsnorm_into(
                        &mut bs.ff2[t * cfg.n_ff..(t + 1) * cfg.n_ff],
                        &bs.ff[t * cfg.n_ff..(t + 1) * cfg.n_ff],
                        &layer.ffn_sub_norm,
                        cfg.eps,
                    );
                }
                self.i2s_matmat_batched_ref(layer.wd, &bs.ff2[..t_count * cfg.n_ff], t_count, &mut bs.fo[..t_count * d]);
                for t in 0..t_count {
                    for i in 0..d {
                        bs.x[t * d + i] += bs.fo[t * d + i];
                    }
                }
            }
            chunk_start += t_count;
        }

        if token_ids.is_empty() {
            return Ok(Vec::new());
        }
        let layers_ms = t_start.map(|ts| ts.elapsed().as_secs_f64() * 1e3);
        let th = if prof { Some(std::time::Instant::now()) } else { None };
        if all_logits && token_ids.len() <= CHUNK {
            let t_count = token_ids.len();
            if bs.xn_all.len() < t_count * d {
                bs.xn_all.resize(t_count * d, 0.0);
            }
            for t in 0..t_count {
                rmsnorm_into(&mut bs.xn_all[t * d..(t + 1) * d], &bs.x[t * d..(t + 1) * d], output_norm, cfg.eps);
            }
            let mut out = vec![0.0f32; t_count * cfg.vocab];
            let xn_view = std::mem::take(&mut bs.xn_all);
            self.head_matmat_batched(&xn_view[..t_count * d], t_count, &mut out, bs)?;
            bs.xn_all = xn_view;
            if let (Some(lm), Some(t0)) = (layers_ms, th) {
                let hm = t0.elapsed().as_secs_f64() * 1e3;
                eprintln!("[bitnet_batch_prof] t={} all_logits=true layers_ms={lm:.2} head_ms={hm:.2} total_ms={:.2}", token_ids.len(), lm + hm);
            }
            return Ok(out);
        }
        let mut logits = vec![0.0f32; cfg.vocab];
        let last_t = (token_ids.len() - 1) % CHUNK;
        if bs.xn_all.len() < d {
            bs.xn_all.resize(d, 0.0);
        }
        rmsnorm_into(&mut bs.xn_all[..d], &bs.x[last_t * d..(last_t + 1) * d], output_norm, cfg.eps);
        self.head_matvec_mt(&bs.xn_all[..d], &mut logits)?;
        if let (Some(lm), Some(t0)) = (layers_ms, th) {
            let hm = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!("[bitnet_batch_prof] t={} all_logits=false layers_ms={lm:.2} head_ms={hm:.2} total_ms={:.2}", token_ids.len(), lm + hm);
        }
        Ok(logits)
    }
}

/// Prompt-Lookup Speculative Decoding (PLD): scan `history` backward for the
/// most recent suffix n-gram match (`n = 4, 3, 2`) and propose up to `max_draft`
/// following tokens. Returns empty when no match exists (0 overhead fallback).
pub fn pld_draft_tokens(history: &[u32], max_draft: usize) -> Vec<u32> {
    let hlen = history.len();
    if max_draft == 0 || hlen < 3 {
        return Vec::new();
    }
    for n in [4usize, 3, 2] {
        if hlen <= n {
            continue;
        }
        let suffix = &history[hlen - n..hlen];
        let mut i = hlen - n;
        while i > 0 {
            i -= 1;
            if &history[i..i + n] == suffix {
                let start = i + n;
                let end = (start + max_draft).min(hlen - 1).max(start);
                if end > start {
                    return history[start..end].to_vec();
                }
            }
        }
    }
    Vec::new()
}

// ---------------------------------------------------------------------------
// GPT2-style BPE tokenizer over GGUF tokens/merges (byte-unicode alphabet)
// ---------------------------------------------------------------------------

pub struct BitNetTokenizer {
    tokens: Vec<String>,
    id_of: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    byte_to_char: HashMap<u8, char>,
    char_to_byte: HashMap<char, u8>,
    pub bos: u32,
    pub eos: u32,
    add_bos: bool,
}

fn gpt2_byte_maps() -> (HashMap<u8, char>, HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::new();
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xAC {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFF {
        bs.push(b);
    }
    let mut cs: Vec<char> = bs.iter().map(|&b| b as char).collect();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&(b as u8)) {
            bs.push(b as u8);
            cs.push(char::from_u32(256 + n).unwrap());
            n += 1;
        }
    }
    let mut b2c = HashMap::new();
    let mut c2b = HashMap::new();
    for (b, c) in bs.iter().zip(cs.iter()) {
        b2c.insert(*b, *c);
        c2b.insert(*c, *b);
    }
    (b2c, c2b)
}

fn pretokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        // Contraction suffixes first (GPT2 pattern alternation order).
        if chars[i] == '\'' {
            let rest: String = chars[i..].iter().collect::<String>().to_lowercase();
            let mut hit: Option<usize> = None;
            for pat in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
                if rest.starts_with(pat) {
                    hit = Some(pat.chars().count());
                    break;
                }
            }
            if let Some(len) = hit {
                out.push(chars[i..i + len].iter().collect());
                i += len;
                continue;
            }
        }
        let mut j = i;
        if chars[j] == ' ' && j + 1 < n && !chars[j + 1].is_whitespace() {
            j += 1;
        }
        if j < n && chars[j].is_alphabetic() {
            while j < n && chars[j].is_alphabetic() {
                j += 1;
            }
        } else if j < n && chars[j].is_numeric() {
            while j < n && chars[j].is_numeric() {
                j += 1;
            }
        } else if j < n && !chars[j].is_whitespace() {
            while j < n && !chars[j].is_whitespace() && !chars[j].is_alphabetic() && !chars[j].is_numeric() {
                j += 1;
            }
        } else {
            // Whitespace run: leave the last space for the next token
            // when more non-space follows (GPT2 \s+(?!\S) behavior).
            let mut k = i;
            while k < n && chars[k].is_whitespace() {
                k += 1;
            }
            j = if k < n && k - i > 1 { k - 1 } else { k };
        }
        if j == i {
            j = i + 1;
        }
        out.push(chars[i..j].iter().collect());
        i = j;
    }
    out
}

impl BitNetTokenizer {
    pub fn load(g: &Gguf) -> io::Result<Self> {
        let tokens = g
            .metadata
            .get_array_str("tokenizer.ggml.tokens")
            .ok_or_else(|| err("missing tokenizer.ggml.tokens"))?;
        let merges = g
            .metadata
            .get_array_str("tokenizer.ggml.merges")
            .unwrap_or_default();
        let mut id_of = HashMap::with_capacity(tokens.len());
        for (id, t) in tokens.iter().enumerate() {
            id_of.entry(t.clone()).or_insert(id as u32);
        }
        let mut ranks = HashMap::with_capacity(merges.len());
        for (rank, line) in merges.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                ranks.insert((a.to_string(), b.to_string()), rank);
            }
        }
        let (byte_to_char, char_to_byte) = gpt2_byte_maps();
        Ok(Self {
            tokens,
            id_of,
            ranks,
            byte_to_char,
            char_to_byte,
            bos: g.metadata.get_u32("tokenizer.ggml.bos_token_id").unwrap_or(128000),
            eos: g.metadata.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(128001),
            add_bos: g.metadata.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
        })
    }

    fn bpe(&self, pretok: &str) -> Vec<u32> {
        let mut word: Vec<String> = pretok
            .bytes()
            .map(|b| self.byte_to_char[&b].to_string())
            .collect();
        loop {
            let mut best: Option<(usize, usize)> = None; // (rank, pos)
            for i in 0..word.len().saturating_sub(1) {
                if let Some(&rank) = self.ranks.get(&(word[i].clone(), word[i + 1].clone())) {
                    if best.is_none() || rank < best.unwrap().0 {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, pos)) = best else { break };
            let merged = format!("{}{}", word[pos], word[pos + 1]);
            word[pos] = merged;
            word.remove(pos + 1);
        }
        let mut ids = Vec::with_capacity(word.len());
        for sym in &word {
            if let Some(&id) = self.id_of.get(sym) {
                ids.push(id);
            } else if sym.chars().count() == 1 {
                let b = self.char_to_byte[&sym.chars().next().unwrap()];
                let key = format!("<0x{b:02X}>");
                if let Some(&id) = self.id_of.get(&key) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    pub fn special_id(&self, s: &str) -> Option<u32> {
        self.id_of.get(s).copied()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        if self.add_bos {
            ids.push(self.bos);
        }
        for pre in pretokenize(text) {
            ids.extend(self.bpe(&pre));
        }
        ids
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        let mut out = String::new();
        let flush = |bytes: &mut Vec<u8>, out: &mut String| {
            if !bytes.is_empty() {
                out.push_str(&String::from_utf8_lossy(bytes));
                bytes.clear();
            }
        };
        for &id in ids {
            let Some(tok) = self.tokens.get(id as usize) else { continue };
            if tok.starts_with("<0x") && tok.ends_with('>') && tok.len() == 6 {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    bytes.push(b);
                    continue;
                }
            }
            if tok.starts_with('<') && tok.ends_with('>') && tok.len() > 2 {
                flush(&mut bytes, &mut out);
                out.push_str(tok);
                continue;
            }
            for ch in tok.chars() {
                match self.char_to_byte.get(&ch) {
                    Some(&b) => bytes.push(b),
                    None => {
                        flush(&mut bytes, &mut out);
                        out.push(ch);
                    }
                }
            }
        }
        flush(&mut bytes, &mut out);
        out
    }
}

// Silence unused-warnings for the stage-1 helper re-export path.
#[allow(dead_code)]
fn _unused(_m: &BitNetModel) {
    let _ = dequant_i2s;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_head_shard_matches_scalar_block32() {
        let rows = 13usize; // exercises 4-row tiles plus tail row
        let bpr = 3usize;
        let d = bpr * 32;
        let mut w = vec![0u8; rows * bpr * 34];
        for r in 0..rows {
            for b in 0..bpr {
                let off = (r * bpr + b) * 34;
                let scale = 0.01 * ((r + 1) as f32) + 0.005 * (b as f32);
                w[off..off + 2].copy_from_slice(&f32_to_f16(scale).to_le_bytes());
                for k in 0..32 {
                    let v = (((r * 31 + b * 17 + k * 7) % 255) as i32 - 127) as i8;
                    w[off + 2 + k] = v as u8;
                }
            }
        }
        let x: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.13).sin() * 1.7).collect();
        let mut xd = Vec::new();
        let mut xq = Vec::new();
        crate::simd::quantize_act_q8(&x, &mut xd, &mut xq);
        let lut = f16_lut();

        let mut y_ref = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0.0f32;
            for b in 0..bpr {
                let bo = (r * bpr + b) * 34;
                let dbits = u16::from_le_bytes([w[bo], w[bo + 1]]);
                let bd = crate::simd::dot_i8_block32(w[bo + 2..].as_ptr() as *const i8, xq[b].as_ptr(), false);
                acc += (lut[dbits as usize] * xd[b]) * (bd as f32);
            }
            y_ref[r] = acc;
        }

        #[cfg(target_arch = "x86_64")]
        if crate::simd::has_avx2_fma() {
            let mut y_vec = vec![0.0f32; rows];
            unsafe {
                let _ = crate::simd::matvec_q8_w8a8_shard_avx2(
                    &w,
                    bpr,
                    0,
                    rows,
                    &xd,
                    &xq,
                    y_vec.as_mut_ptr(),
                    lut,
                    false,
                );
            }
            for r in 0..rows {
                assert_eq!(
                    y_vec[r].to_bits(),
                    y_ref[r].to_bits(),
                    "row {r} mismatch: vec={} ref={}",
                    y_vec[r],
                    y_ref[r]
                );
            }

            let mut y_fast = vec![0.0f32; rows];
            unsafe {
                crate::simd::matvec_q8_w8a8_head_fast_avx2(
                    &w,
                    bpr,
                    0,
                    rows,
                    &xd,
                    &xq,
                    y_fast.as_mut_ptr(),
                    lut,
                );
            }
            let (mut dot, mut na, mut nb, mut md) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for r in 0..rows {
                let a = y_fast[r] as f64;
                let b = y_ref[r] as f64;
                dot += a * b;
                na += a * a;
                nb += b * b;
                md = md.max((y_fast[r] - y_ref[r]).abs());
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(cos >= 0.9999999, "head_fast cos too low: {cos}");
            assert!(md < 1e-4, "head_fast max_diff too high: {md}");
        }
    }

    #[test]
    fn i2s_shard4_fast_matches_row_dot() {
        let rows = 13usize; // 3 full 4-row tiles + 1 tail row
        let nb = 3usize;    // 384 cols
        let cols = nb * 128;
        let scale = 1.75f32;
        let mut w = vec![0u8; rows * nb * 32 + 32];
        for r in 0..rows {
            for bi in 0..nb {
                for gp in 0..32 {
                    // codes strictly in {0,1,2} across all 4 packed planes
                    let c0 = ((r * 3 + bi + gp) % 3) as u8;
                    let c1 = ((r * 5 + bi * 2 + gp) % 3) as u8;
                    let c2 = ((r + bi * 3 + gp * 2) % 3) as u8;
                    let c3 = ((r * 7 + bi + gp * 3) % 3) as u8;
                    w[(r * nb + bi) * 32 + gp] = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
                }
            }
        }
        w[rows * cols / 4..rows * cols / 4 + 4].copy_from_slice(&scale.to_le_bytes());

        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.09).cos() * 2.1).collect();
        let mut xd = Vec::new();
        let mut xq = Vec::new();
        crate::simd::quantize_act_q8(&x, &mut xd, &mut xq);
        let bs: Vec<i32> = xq.iter().map(|b| b.iter().map(|&v| v as i32).sum()).collect();
        let mut x_corr = 0.0f32;
        for (b, d_val) in bs.iter().zip(xd.iter()) {
            x_corr += d_val * (*b as f32);
        }

        #[cfg(target_arch = "x86_64")]
        if crate::simd::has_avx2_fma() {
            let mut y_ref = vec![0.0f32; rows];
            let mut y_fast = vec![0.0f32; rows];
            let stride = nb * 32;
            for r in 0..rows {
                y_ref[r] = unsafe { i2s_row_dot_avx2(&w[r * stride..(r + 1) * stride], scale, &xq, &xd, &bs) };
            }
            unsafe {
                i2s_shard4_fast_avx2(w.as_ptr(), nb, scale, 0, rows, &xq, &xd, x_corr, y_fast.as_mut_ptr());
            }
            let (mut dot, mut na, mut nb2, mut md) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for r in 0..rows {
                let a = y_fast[r] as f64;
                let b = y_ref[r] as f64;
                dot += a * b;
                na += a * a;
                nb2 += b * b;
                md = md.max((y_fast[r] - y_ref[r]).abs());
            }
            let cos = dot / (na.sqrt() * nb2.sqrt());
            assert!(cos >= 0.9999999, "i2s_shard4_fast cos too low: {cos}");
            assert!(md < 1e-3, "i2s_shard4_fast max_diff too high: {md}");
        }
    }

    #[test]
    fn i2s_shard4_i16_bit_exact_vs_scalar() {
        let rows = 13usize;
        let nb = 20usize; // > 16 blocks to exercise i16 -> i32 chunk flush boundary!
        let cols = nb * 128;
        let scale = 1.5f32;
        let mut w = vec![0u8; rows * nb * 32 + 32];
        for r in 0..rows {
            for bi in 0..nb {
                for gp in 0..32 {
                    let c0 = ((r * 3 + bi + gp) % 3) as u8;
                    let c1 = ((r * 5 + bi * 2 + gp) % 3) as u8;
                    let c2 = ((r + bi * 3 + gp * 2) % 3) as u8;
                    let c3 = ((r * 7 + bi + gp * 3) % 3) as u8;
                    w[(r * nb + bi) * 32 + gp] = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
                }
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).sin() * 2.3).collect();
        let mut q_pt = Vec::new();
        let (dx, x_sum) = quantize_act_per_tensor(&x, &mut q_pt);
        let combined = dx * scale;

        let mut y_ref = vec![0.0f32; rows];
        let stride = nb * 32;
        for r in 0..rows {
            let mut acc = 0i32;
            for bi in 0..nb {
                let blk = &w[r * stride + bi * 32..r * stride + (bi + 1) * 32];
                let base = bi * 128;
                for gp in 0..32 {
                    let b = blk[gp];
                    acc += (((b >> 6) & 3) as i32 - 1) * q_pt[base + gp] as i32;
                    acc += (((b >> 4) & 3) as i32 - 1) * q_pt[base + gp + 32] as i32;
                    acc += (((b >> 2) & 3) as i32 - 1) * q_pt[base + gp + 64] as i32;
                    acc += ((b & 3) as i32 - 1) * q_pt[base + gp + 96] as i32;
                }
            }
            y_ref[r] = acc as f32 * combined;
        }

        #[cfg(target_arch = "x86_64")]
        if crate::simd::has_avx2_fma() {
            let mut y_i16 = vec![0.0f32; rows];
            unsafe {
                i2s_shard4_i16_avx2(w.as_ptr(), nb, combined, 0, rows, q_pt.as_ptr(), x_sum, y_i16.as_mut_ptr());
            }
            for r in 0..rows {
                assert_eq!(
                    y_i16[r].to_bits(),
                    y_ref[r].to_bits(),
                    "row {r} mismatch: i16={} ref={}",
                    y_i16[r],
                    y_ref[r]
                );
            }
        }
    }

    #[test]
    fn q4_0_head_fast_matches_scalar() {
        let rows = 13usize; // 3 full 4-row tiles + 1 tail row
        let bpr = 3usize;
        let d = bpr * 32;
        let mut w = vec![0u8; rows * bpr * 18];
        for r in 0..rows {
            for b in 0..bpr {
                let off = (r * bpr + b) * 18;
                let scale = 0.02 * ((r + 1) as f32) + 0.01 * (b as f32);
                w[off..off + 2].copy_from_slice(&f32_to_f16(scale).to_le_bytes());
                for k in 0..16 {
                    let q0 = ((r * 3 + b * 5 + k * 7) % 16) as u8;
                    let q1 = ((r * 5 + b * 2 + k * 11) % 16) as u8;
                    w[off + 2 + k] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                }
            }
        }
        let x: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.17).sin() * 1.9).collect();
        let mut xd = Vec::new();
        let mut xq = Vec::new();
        crate::simd::quantize_act_q8(&x, &mut xd, &mut xq);
        let xd_bs8: Vec<f32> = xq
            .iter()
            .zip(xd.iter())
            .map(|(blk, &dx)| dx * 8.0 * (blk.iter().map(|&v| v as i32).sum::<i32>() as f32))
            .collect();
        let lut = f16_lut();

        let mut y_ref = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0.0f32;
            for b in 0..bpr {
                let bo = (r * bpr + b) * 18;
                let dw = lut[u16::from_le_bytes([w[bo], w[bo + 1]]) as usize];
                let mut idot = 0i32;
                for k in 0..16 {
                    let byte = w[bo + 2 + k];
                    idot += ((byte & 0x0F) as i32 - 8) * (xq[b][k] as i32);
                    idot += (((byte >> 4) & 0x0F) as i32 - 8) * (xq[b][k + 16] as i32);
                }
                acc += (dw * xd[b]) * (idot as f32);
            }
            y_ref[r] = acc;
        }

        #[cfg(target_arch = "x86_64")]
        if crate::simd::has_avx2_fma() {
            let mut y_fast = vec![0.0f32; rows];
            unsafe {
                crate::simd::matvec_q4_0_head_fast_avx2(&w, bpr, 0, rows, &xd, &xq, &xd_bs8, y_fast.as_mut_ptr(), lut);
            }
            let (mut dot, mut na, mut nb2, mut md) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for r in 0..rows {
                let a = y_fast[r] as f64;
                let b = y_ref[r] as f64;
                dot += a * b;
                na += a * a;
                nb2 += b * b;
                md = md.max((y_fast[r] - y_ref[r]).abs());
            }
            let cos = dot / (na.sqrt() * nb2.sqrt());
            assert!(cos >= 0.9999999, "q4_0_head_fast cos too low: {cos}");
            assert!(md < 1e-4, "q4_0_head_fast max_diff too high: {md}");
        }
    }

    #[test]
    fn wd_col_sparse_and_wu_skip_bit_exact() {
        let rows = 256usize;
        let cols = 512usize; // 400+ cols -> exercises multi-chunk i16->i32 flush!
        let nb = cols / 128;
        let scale = 0.37f32;
        let mut w = vec![0u8; rows * nb * 32 + 4];
        w[rows * nb * 32..].copy_from_slice(&scale.to_le_bytes());
        for r in 0..rows {
            for bi in 0..nb {
                for gp in 0..32 {
                    let c0 = ((r * 3 + bi + gp) % 3) as u8;
                    let c1 = ((r + bi * 5 + gp * 3) % 3) as u8;
                    let c2 = ((r * 7 + bi + gp * 2) % 3) as u8;
                    let c3 = ((r * 11 + bi * 3 + gp) % 3) as u8;
                    w[(r * nb + bi) * 32 + gp] = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
                }
            }
        }
        // Sparse activation (~70% zeros across all 512 columns, >200 active cols to exercise chunking)
        let x: Vec<f32> = (0..cols)
            .map(|i| if i % 3 == 0 { 0.0 } else { ((i as f32) * 0.13).sin() * 2.1 })
            .collect();
        let mut q_pt = Vec::new();
        let (dx, x_sum) = quantize_act_per_tensor(&x, &mut q_pt);
        let combined = dx * scale;

        #[cfg(target_arch = "x86_64")]
        if crate::simd::has_avx2_fma() {
            let mut y_dense = vec![0.0f32; rows];
            unsafe {
                i2s_shard4_i16_avx2(w.as_ptr(), nb, combined, 0, rows, q_pt.as_ptr(), x_sum, y_dense.as_mut_ptr());
            }

            // 1. Test column-major sparse `wd_col` vpshufb bit-exact match
            let pool = crate::pool::ThreadPool::new(4);
            let wd_col = build_wd_col(&w[..rows * nb * 32], rows, cols, &pool);
            let active_cols: Vec<(u16, i8)> = q_pt
                .iter()
                .enumerate()
                .filter(|&(_, &q)| q != 0)
                .map(|(c, &q)| (c as u16, q))
                .collect();
            let mut y_col = vec![0.0f32; rows];
            for tb in 0..(rows / 128) {
                unsafe {
                    i2s_wd_col_tile_avx2(
                        wd_col.as_ptr().add(tb * cols * 32),
                        &active_cols,
                        combined,
                        y_col.as_mut_ptr().add(tb * 128),
                    );
                }
            }
            for r in 0..rows {
                assert_eq!(
                    y_col[r].to_bits(),
                    y_dense[r].to_bits(),
                    "wd_col sparse mismatch at row {r}: col={} dense={}",
                    y_col[r],
                    y_dense[r]
                );
            }

            // 2. Test indexed sparse `wu` row-skip bit-exact match on selected rows
            let active_rows: Vec<u16> = (0..rows as u16).filter(|&r| r % 2 == 1 || r % 5 == 0).collect();
            let mut y_idx = vec![0.0f32; rows];
            unsafe {
                i2s_shard_indexed_i16_avx2(w.as_ptr(), nb, combined, &active_rows, q_pt.as_ptr(), x_sum, y_idx.as_mut_ptr());
            }
            for &r in &active_rows {
                let ri = r as usize;
                assert_eq!(
                    y_idx[ri].to_bits(),
                    y_dense[ri].to_bits(),
                    "wu indexed skip mismatch at row {ri}"
                );
            }
        }
    }

    #[test]
    fn i2s_matmat_2row_tile_bit_exact_vs_shard4() {
        let rows = 9usize;
        let nb = 20usize; // crosses 16-block i16->i32 flush boundary
        let cols = nb * 128;
        let t_count = 7usize; // 4 + 3
        let scale = 0.42f32;
        let mut w = vec![0u8; rows * nb * 32 + 4];
        w[rows * nb * 32..].copy_from_slice(&scale.to_le_bytes());
        for r in 0..rows {
            for bi in 0..nb {
                for gp in 0..32 {
                    let c0 = ((r * 3 + bi + gp) % 3) as u8;
                    let c1 = ((r + bi * 5 + gp * 3) % 3) as u8;
                    let c2 = ((r * 7 + bi + gp * 2) % 3) as u8;
                    let c3 = ((r * 11 + bi * 3 + gp) % 3) as u8;
                    w[(r * nb + bi) * 32 + gp] = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
                }
            }
        }
        let mut q_all = Vec::with_capacity(t_count * cols);
        let mut dx_all = Vec::with_capacity(t_count);
        let mut xs_all = Vec::with_capacity(t_count);
        let mut tmp_q = Vec::new();
        for t in 0..t_count {
            let x: Vec<f32> = (0..cols)
                .map(|c| (((t * 17 + c * 11) % 97) as f32 - 48.0) * 0.05)
                .collect();
            let (dx, xs) = quantize_act_per_tensor(&x, &mut tmp_q);
            q_all.extend_from_slice(&tmp_q);
            dx_all.push(dx);
            xs_all.push(xs);
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::has_avx2_fma() {
            let mut y_tile = vec![0.0f32; t_count * rows];
            unsafe {
                i2s_matmat_tile_i16_avx2(
                    w.as_ptr(),
                    nb,
                    cols,
                    scale,
                    0,
                    rows,
                    t_count,
                    &q_all,
                    &dx_all,
                    &xs_all,
                    y_tile.as_mut_ptr(),
                    rows,
                );
            }
            let mut y_ref = vec![0.0f32; rows];
            for t in 0..t_count {
                unsafe {
                    i2s_shard4_i16_avx2(
                        w.as_ptr(),
                        nb,
                        dx_all[t] * scale,
                        0,
                        rows,
                        q_all[t * cols..].as_ptr(),
                        xs_all[t],
                        y_ref.as_mut_ptr(),
                    );
                }
                for r in 0..rows {
                    assert_eq!(
                        y_tile[t * rows + r].to_bits(),
                        y_ref[r].to_bits(),
                        "2row tile mismatch t={t} r={r}: {} vs {}",
                        y_tile[t * rows + r],
                        y_ref[r]
                    );
                }
            }
        }
    }
}
