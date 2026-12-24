//! Whole-shard runtime-dispatched x86_64 AVX2 + FMA kernels for Q8_0, W8A8 Fused ABFT,
//! In-Register Unpacked Block-32 Base-4 (`P4_3` 6.5 bpw & `P4_2` 4.5 bpw), and F32 dot products.

use crate::f16::f16_to_f32;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub const P4_DIGIT_LUT: [[i8; 4]; 256] = {
    let mut lut = [[0i8; 4]; 256];
    let mut b = 0usize;
    while b < 256 {
        let c0 = (b & 3) as i8;
        let c1 = ((b >> 2) & 3) as i8;
        let c2 = ((b >> 4) & 3) as i8;
        let c3 = ((b >> 6) & 3) as i8;
        lut[b] = [2 * c0 - 3, 2 * c1 - 3, 2 * c2 - 3, 2 * c3 - 3];
        b += 1;
    }
    lut
};

/// Quantize FP32 activations per 32-element block into `x_d` scales and `x_q` clamped strictly to `[-127, 127]`.
pub fn quantize_act_q8(x: &[f32], out_d: &mut Vec<f32>, out_q: &mut Vec<[i8; 32]>) {
    let nb = x.len() / 32;
    out_d.clear();
    out_q.clear();
    out_d.reserve(nb);
    out_q.reserve(nb);
    for b in 0..nb {
        let xb = &x[b * 32..b * 32 + 32];
        let mut amax = 0.0f32;
        for &v in xb {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0i8; 32];
        for k in 0..32 {
            qs[k] = (xb[k] * id).round().clamp(-127.0, 127.0) as i8;
        }
        out_d.push(d);
        out_q.push(qs);
    }
}

/// Quantize FP32 activations per 32-element block and compute per-32 and per-16
/// integer sums needed for zero-offset bias correction in Q4_0 / Q5_0 / Q4_K / Q6_K.
pub fn quantize_act_q8_with_sums(
    x: &[f32],
    out_d: &mut Vec<f32>,
    out_q: &mut Vec<[i8; 32]>,
    out_sum32: &mut Vec<i32>,
    out_sum16: &mut Vec<i32>,
) {
    let nb = x.len() / 32;
    out_d.clear();
    out_q.clear();
    out_sum32.clear();
    out_sum16.clear();
    out_d.reserve(nb);
    out_q.reserve(nb);
    out_sum32.reserve(nb);
    out_sum16.reserve(nb * 2);
    for b in 0..nb {
        let xb = &x[b * 32..b * 32 + 32];
        let mut amax = 0.0f32;
        for &v in xb {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0i8; 32];
        let mut s_lo = 0i32;
        let mut s_hi = 0i32;
        for k in 0..16 {
            let q = (xb[k] * id).round().clamp(-127.0, 127.0) as i8;
            qs[k] = q;
            s_lo += q as i32;
        }
        for k in 16..32 {
            let q = (xb[k] * id).round().clamp(-127.0, 127.0) as i8;
            qs[k] = q;
            s_hi += q as i32;
        }
        out_d.push(d);
        out_q.push(qs);
        out_sum32.push(s_lo + s_hi);
        out_sum16.push(s_lo);
        out_sum16.push(s_hi);
    }
}

#[inline(always)]
pub fn dot_i8_block32_scalar(w: &[i8; 32], x: &[i8; 32]) -> i32 {
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    let mut s3 = 0i32;
    let mut k = 0usize;
    while k < 32 {
        s0 += (w[k] as i32) * (x[k] as i32);
        s1 += (w[k + 1] as i32) * (x[k + 1] as i32);
        s2 += (w[k + 2] as i32) * (x[k + 2] as i32);
        s3 += (w[k + 3] as i32) * (x[k + 3] as i32);
        k += 4;
    }
    (s0 + s1) + (s2 + s3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn hsum_i32_avx2(p32: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256::<1>(p32);
    let lo = _mm256_castsi256_si128(p32);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0x4E>(s4));
    let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0xB1>(s2));
    _mm_cvtsi128_si32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_f32_avx2(acc: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(acc);
    let lo = _mm256_castps256_ps128(acc);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2));
    _mm_cvtss_f32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_plane_2bit_avx2(
    ptr: *const u8,
    shuf4: __m256i,
    m0: __m256i,
    m1: __m256i,
    m2: __m256i,
    m3: __m256i,
) -> __m256i {
    let q64 = _mm_loadl_epi64(ptr as *const __m128i);
    let dup = _mm256_shuffle_epi8(_mm256_broadcastq_epi64(q64), shuf4);
    let c0 = _mm256_and_si256(dup, m0);
    let c1 = _mm256_and_si256(_mm256_srli_epi16::<2>(dup), m1);
    let c2 = _mm256_and_si256(_mm256_srli_epi16::<4>(dup), m2);
    let c3 = _mm256_and_si256(_mm256_srli_epi16::<6>(dup), m3);
    _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_p4_3_i8_avx2(
    blk_p: *const u8,
    shuf4: __m256i,
    m0: __m256i,
    m1: __m256i,
    m2: __m256i,
    m3: __m256i,
    bias63: __m256i,
    bias60: __m256i,
    drop_fine: bool,
) -> __m256i {
    let p2 = unpack_plane_2bit_avx2(blk_p.add(2), shuf4, m0, m1, m2, m3);
    let p1 = unpack_plane_2bit_avx2(blk_p.add(10), shuf4, m0, m1, m2, m3);
    let idx2 = _mm256_or_si256(_mm256_slli_epi16::<4>(p2), _mm256_slli_epi16::<2>(p1));
    if drop_fine {
        _mm256_sub_epi8(_mm256_add_epi8(idx2, idx2), bias60)
    } else {
        let p0 = unpack_plane_2bit_avx2(blk_p.add(18), shuf4, m0, m1, m2, m3);
        let idx = _mm256_or_si256(idx2, p0);
        _mm256_sub_epi8(_mm256_add_epi8(idx, idx), bias63)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_q8_w8a8_shard_avx2(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
    do_abft: bool,
) -> (i64, i64) {
    let stride = bpr * 34;
    let base_ptr = slice.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let mut shard_lhs = 0i64;
    let mut shard_ssum = 0i64;

    let mut r = r0;
    while r + 4 <= r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut p1 = base_ptr.add((r + 1) * stride);
        let mut p2 = base_ptr.add((r + 2) * stride);
        let mut p3 = base_ptr.add((r + 3) * stride);
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut ri0 = 0i64;
        let mut ri1 = 0i64;
        let mut ri2 = 0i64;
        let mut ri3 = 0i64;

        for b in 0..bpr {
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let xd = x_d[b];

            macro_rules! step_row {
                ($p:ident, $acc:ident, $ri:ident) => {{
                    let dbits = u16::from_le_bytes([*$p, *$p.add(1)]);
                    if do_abft {
                        shard_ssum += dbits as i64;
                    }
                    let w = _mm256_loadu_si256($p.add(2) as *const __m256i);
                    let aw = _mm256_sign_epi8(w, w);
                    let sx = _mm256_sign_epi8(x_vec, w);
                    let d = hsum_i32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones));
                    $acc += (lut[dbits as usize] * xd) * (d as f32);
                    if do_abft {
                        $ri += d as i64;
                    }
                    $p = $p.add(34);
                }};
            }

            step_row!(p0, acc0, ri0);
            step_row!(p1, acc1, ri1);
            step_row!(p2, acc2, ri2);
            step_row!(p3, acc3, ri3);
        }
        *out_ptr.add(r) = acc0;
        *out_ptr.add(r + 1) = acc1;
        *out_ptr.add(r + 2) = acc2;
        *out_ptr.add(r + 3) = acc3;
        shard_lhs += ri0 + ri1 + ri2 + ri3;
        r += 4;
    }

    while r < r1 {
        let mut p = base_ptr.add(r * stride);
        let mut acc = 0.0f32;
        let mut ri = 0i64;
        for b in 0..bpr {
            let dbits = u16::from_le_bytes([*p, *p.add(1)]);
            if do_abft {
                shard_ssum += dbits as i64;
            }
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let w = _mm256_loadu_si256(p.add(2) as *const __m256i);
            let d = hsum_i32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x_vec, w)), ones));
            acc += (lut[dbits as usize] * x_d[b]) * (d as f32);
            if do_abft {
                ri += d as i64;
            }
            p = p.add(34);
        }
        *out_ptr.add(r) = acc;
        shard_lhs += ri;
        r += 1;
    }
    (shard_lhs, shard_ssum)
}

/// Single-hsum 4-row AVX2+FMA Q8_0 head matvec:
/// Keeps 8-lane `f32` vector accumulators across all blocks and runs
/// `hsum_ps_avx2` once per row (80x fewer horizontal reductions than
/// `matvec_q8_w8a8_shard_avx2` at `d=2560`). Safe for LM heads (no
/// recursive KV feedback loop).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_q8_w8a8_head_fast_avx2(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
) {
    let stride = bpr * 34;
    let base_ptr = slice.as_ptr();
    let ones = _mm256_set1_epi16(1);

    let mut r = r0;
    while r + 4 <= r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut p1 = base_ptr.add((r + 1) * stride);
        let mut p2 = base_ptr.add((r + 2) * stride);
        let mut p3 = base_ptr.add((r + 3) * stride);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for b in 0..bpr {
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let xd = x_d[b];

            macro_rules! step_row_lane {
                ($p:ident, $acc:ident) => {{
                    let dbits = u16::from_le_bytes([*$p, *$p.add(1)]);
                    let s = _mm256_set1_ps(lut[dbits as usize] * xd);
                    let w = _mm256_loadu_si256($p.add(2) as *const __m256i);
                    let aw = _mm256_sign_epi8(w, w);
                    let sx = _mm256_sign_epi8(x_vec, w);
                    let d32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                    $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), s, $acc);
                    $p = $p.add(34);
                }};
            }

            step_row_lane!(p0, acc0);
            step_row_lane!(p1, acc1);
            step_row_lane!(p2, acc2);
            step_row_lane!(p3, acc3);
        }
        *out_ptr.add(r) = hsum_ps_avx2(acc0);
        *out_ptr.add(r + 1) = hsum_ps_avx2(acc1);
        *out_ptr.add(r + 2) = hsum_ps_avx2(acc2);
        *out_ptr.add(r + 3) = hsum_ps_avx2(acc3);
        r += 4;
    }

    while r < r1 {
        let mut p = base_ptr.add(r * stride);
        let mut acc = _mm256_setzero_ps();
        for b in 0..bpr {
            let dbits = u16::from_le_bytes([*p, *p.add(1)]);
            let s = _mm256_set1_ps(lut[dbits as usize] * x_d[b]);
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let w = _mm256_loadu_si256(p.add(2) as *const __m256i);
            let d32 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x_vec, w)), ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), s, acc);
            p = p.add(34);
        }
        *out_ptr.add(r) = hsum_ps_avx2(acc);
        r += 1;
    }
}

/// Single-hsum 8-row AVX2+FMA Q8_0 GEMV kernel:
/// Shares activation loads (`x_vec`, `xd`) across 8 output rows and keeps
/// 8-lane `f32` vector accumulators across all blocks, running `hsum_ps_avx2`
/// once per row instead of per 32 weights or every 16 blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_q8_w8a8_gemm8_fast_avx2(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
) {
    let stride = bpr * 34;
    let base_ptr = slice.as_ptr();
    let ones = _mm256_set1_epi16(1);

    let mut r = r0;
    while r + 8 <= r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut p1 = base_ptr.add((r + 1) * stride);
        let mut p2 = base_ptr.add((r + 2) * stride);
        let mut p3 = base_ptr.add((r + 3) * stride);
        let mut p4 = base_ptr.add((r + 4) * stride);
        let mut p5 = base_ptr.add((r + 5) * stride);
        let mut p6 = base_ptr.add((r + 6) * stride);
        let mut p7 = base_ptr.add((r + 7) * stride);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut a4 = _mm256_setzero_ps();
        let mut a5 = _mm256_setzero_ps();
        let mut a6 = _mm256_setzero_ps();
        let mut a7 = _mm256_setzero_ps();

        for b in 0..bpr {
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let xd = x_d[b];

            macro_rules! step_g8 {
                ($p:ident, $acc:ident) => {{
                    let dbits = u16::from_le_bytes([*$p, *$p.add(1)]);
                    let s = _mm256_set1_ps(lut[dbits as usize] * xd);
                    let w = _mm256_loadu_si256($p.add(2) as *const __m256i);
                    let aw = _mm256_sign_epi8(w, w);
                    let sx = _mm256_sign_epi8(x_vec, w);
                    let d32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                    $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), s, $acc);
                    $p = $p.add(34);
                }};
            }

            step_g8!(p0, a0);
            step_g8!(p1, a1);
            step_g8!(p2, a2);
            step_g8!(p3, a3);
            step_g8!(p4, a4);
            step_g8!(p5, a5);
            step_g8!(p6, a6);
            step_g8!(p7, a7);
        }
        *out_ptr.add(r) = hsum_ps_avx2(a0);
        *out_ptr.add(r + 1) = hsum_ps_avx2(a1);
        *out_ptr.add(r + 2) = hsum_ps_avx2(a2);
        *out_ptr.add(r + 3) = hsum_ps_avx2(a3);
        *out_ptr.add(r + 4) = hsum_ps_avx2(a4);
        *out_ptr.add(r + 5) = hsum_ps_avx2(a5);
        *out_ptr.add(r + 6) = hsum_ps_avx2(a6);
        *out_ptr.add(r + 7) = hsum_ps_avx2(a7);
        r += 8;
    }

    if r < r1 {
        matvec_q8_w8a8_head_fast_avx2(slice, bpr, r, r1, x_d, x_q, out_ptr, lut);
    }
}

/// Single-hsum 4-row AVX2+FMA Q4_0 head matvec:
/// Standard Q4_0 block layout: `[f16 d][16 packed nibble bytes]` (18 B/32 weights,
/// low nibbles = weights 0..15, high nibbles = weights 16..31, bias -8).
/// Uses unsigned `0..15` directly with `_mm256_maddubs_epi16` (no sign flips!)
/// and applies `-8 * dx * sum(xq[b]) * dw` via precomputed `xd_bs8[b]`.
/// Cuts BitNet 2B head stream bytes from 656 MB (F16) / 328 MB (Q8) -> 164 MB.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_q4_0_head_fast_avx2(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    xd_bs8: &[f32],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
) {
    let stride = bpr * 18;
    let base_ptr = slice.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let m0f = _mm_set1_epi8(0x0F);

    let mut r = r0;
    while r + 4 <= r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut p1 = base_ptr.add((r + 1) * stride);
        let mut p2 = base_ptr.add((r + 2) * stride);
        let mut p3 = base_ptr.add((r + 3) * stride);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        let mut c2 = 0.0f32;
        let mut c3 = 0.0f32;

        for b in 0..bpr {
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let xd = x_d[b];
            let xcb = xd_bs8[b];

            macro_rules! step_q4 {
                ($p:ident, $acc:ident, $c:ident) => {{
                    let dbits = u16::from_le_bytes([*$p, *$p.add(1)]);
                    let dw = lut[dbits as usize];
                    let s = _mm256_set1_ps(dw * xd);
                    let raw = _mm_loadu_si128($p.add(2) as *const __m128i);
                    let lo = _mm_and_si128(raw, m0f);
                    let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), m0f);
                    let q4 = _mm256_set_m128i(hi, lo);
                    let d32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, x_vec), ones);
                    $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), s, $acc);
                    $c += dw * xcb;
                    $p = $p.add(18);
                }};
            }

            step_q4!(p0, acc0, c0);
            step_q4!(p1, acc1, c1);
            step_q4!(p2, acc2, c2);
            step_q4!(p3, acc3, c3);
        }
        *out_ptr.add(r) = hsum_ps_avx2(acc0) - c0;
        *out_ptr.add(r + 1) = hsum_ps_avx2(acc1) - c1;
        *out_ptr.add(r + 2) = hsum_ps_avx2(acc2) - c2;
        *out_ptr.add(r + 3) = hsum_ps_avx2(acc3) - c3;
        r += 4;
    }

    while r < r1 {
        let mut p = base_ptr.add(r * stride);
        let mut acc = _mm256_setzero_ps();
        let mut c = 0.0f32;
        for b in 0..bpr {
            let dbits = u16::from_le_bytes([*p, *p.add(1)]);
            let dw = lut[dbits as usize];
            let s = _mm256_set1_ps(dw * x_d[b]);
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let raw = _mm_loadu_si128(p.add(2) as *const __m128i);
            let lo = _mm_and_si128(raw, m0f);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), m0f);
            let q4 = _mm256_set_m128i(hi, lo);
            let d32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, x_vec), ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), s, acc);
            c += dw * xd_bs8[b];
            p = p.add(18);
        }
        *out_ptr.add(r) = hsum_ps_avx2(acc) - c;
        r += 1;
    }
}

/// 2-row variant of the W8A8 shard: identical per-row
/// math and accumulation order, narrower interleave to test
/// register-pressure effects in decode.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_q8_w8a8_shard2_avx2(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
    do_abft: bool,
) -> (i64, i64) {
    let stride = bpr * 34;
    let base_ptr = slice.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let mut shard_lhs = 0i64;
    let mut shard_ssum = 0i64;
    let mut r = r0;
    while r + 2 <= r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut p1 = base_ptr.add((r + 1) * stride);
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut ri0 = 0i64;
        let mut ri1 = 0i64;
        for b in 0..bpr {
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let xd = x_d[b];

            macro_rules! step_row2 {
                ($p:ident, $acc:ident, $ri:ident) => {{
                    let dbits = u16::from_le_bytes([*$p, *$p.add(1)]);
                    if do_abft {
                        shard_ssum += dbits as i64;
                    }
                    let w = _mm256_loadu_si256($p.add(2) as *const __m256i);
                    let aw = _mm256_sign_epi8(w, w);
                    let sx = _mm256_sign_epi8(x_vec, w);
                    let d = hsum_i32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones));
                    $acc += (lut[dbits as usize] * xd) * (d as f32);
                    if do_abft {
                        $ri += d as i64;
                    }
                    $p = $p.add(34);
                }};
            }

            step_row2!(p0, acc0, ri0);
            step_row2!(p1, acc1, ri1);
        }
        *out_ptr.add(r) = acc0;
        *out_ptr.add(r + 1) = acc1;
        shard_lhs += ri0 + ri1;
        r += 2;
    }
    if r < r1 {
        let (sl, ss) = matvec_q8_w8a8_shard_avx2(slice, bpr, r, r1, x_d, x_q, out_ptr, lut, do_abft);
        shard_lhs += sl;
        shard_ssum += ss;
    }
    (shard_lhs, shard_ssum)
}

/// 4-row shard with software prefetch 8 blocks ahead per row
///: identical math to `matvec_q8_w8a8_shard_avx2`,
/// prefetch hints only.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_q8_w8a8_shardpf_avx2(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
    do_abft: bool,
) -> (i64, i64) {
    let stride = bpr * 34;
    let base_ptr = slice.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let mut shard_lhs = 0i64;
    let mut shard_ssum = 0i64;

    let mut r = r0;
    while r + 4 <= r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut p1 = base_ptr.add((r + 1) * stride);
        let mut p2 = base_ptr.add((r + 2) * stride);
        let mut p3 = base_ptr.add((r + 3) * stride);
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut ri0 = 0i64;
        let mut ri1 = 0i64;
        let mut ri2 = 0i64;
        let mut ri3 = 0i64;

        for b in 0..bpr {
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let xd = x_d[b];
            _mm_prefetch::<_MM_HINT_T0>(p0.add(34 * 8) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(p1.add(34 * 8) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(p2.add(34 * 8) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(p3.add(34 * 8) as *const i8);

            macro_rules! step_row_pf {
                ($p:ident, $acc:ident, $ri:ident) => {{
                    let dbits = u16::from_le_bytes([*$p, *$p.add(1)]);
                    if do_abft {
                        shard_ssum += dbits as i64;
                    }
                    let w = _mm256_loadu_si256($p.add(2) as *const __m256i);
                    let aw = _mm256_sign_epi8(w, w);
                    let sx = _mm256_sign_epi8(x_vec, w);
                    let d = hsum_i32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones));
                    $acc += (lut[dbits as usize] * xd) * (d as f32);
                    if do_abft {
                        $ri += d as i64;
                    }
                    $p = $p.add(34);
                }};
            }

            step_row_pf!(p0, acc0, ri0);
            step_row_pf!(p1, acc1, ri1);
            step_row_pf!(p2, acc2, ri2);
            step_row_pf!(p3, acc3, ri3);
        }
        *out_ptr.add(r) = acc0;
        *out_ptr.add(r + 1) = acc1;
        *out_ptr.add(r + 2) = acc2;
        *out_ptr.add(r + 3) = acc3;
        shard_lhs += ri0 + ri1 + ri2 + ri3;
        r += 4;
    }
    if r < r1 {
        let (sl, ss) = matvec_q8_w8a8_shard_avx2(slice, bpr, r, r1, x_d, x_q, out_ptr, lut, do_abft);
        shard_lhs += sl;
        shard_ssum += ss;
    }
    (shard_lhs, shard_ssum)
}

/// Split-accumulator 4-row W8A8 shard: two independent
/// scalar accumulators per row over even/odd blocks, halving the
/// dependent-add chain length. Per-block integer dots and float
/// expressions are identical to the proven shard; only the final
/// per-row sum grouping differs (one extra add per row).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_q8_w8a8_shardsa_avx2(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
    do_abft: bool,
) -> (i64, i64) {
    let stride = bpr * 34;
    let base_ptr = slice.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let mut shard_lhs = 0i64;
    let mut shard_ssum = 0i64;

    macro_rules! step_sa {
        ($p:ident, $acc:ident, $ri:ident, $xv:ident, $xd:ident) => {{
            let dbits = u16::from_le_bytes([*$p, *$p.add(1)]);
            if do_abft {
                shard_ssum += dbits as i64;
            }
            let w = _mm256_loadu_si256($p.add(2) as *const __m256i);
            let aw = _mm256_sign_epi8(w, w);
            let sx = _mm256_sign_epi8($xv, w);
            let d = hsum_i32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones));
            $acc += (lut[dbits as usize] * $xd) * (d as f32);
            if do_abft {
                $ri += d as i64;
            }
            $p = $p.add(34);
        }};
    }

    let mut r = r0;
    while r + 4 <= r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut p1 = base_ptr.add((r + 1) * stride);
        let mut p2 = base_ptr.add((r + 2) * stride);
        let mut p3 = base_ptr.add((r + 3) * stride);
        let (mut e0, mut e1, mut e2, mut e3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut o0, mut o1, mut o2, mut o3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut ri0, mut ri1, mut ri2, mut ri3) = (0i64, 0i64, 0i64, 0i64);
        let mut b = 0usize;
        while b < bpr {
            {
                let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
                let xd = x_d[b];
                step_sa!(p0, e0, ri0, x_vec, xd);
                step_sa!(p1, e1, ri1, x_vec, xd);
                step_sa!(p2, e2, ri2, x_vec, xd);
                step_sa!(p3, e3, ri3, x_vec, xd);
            }
            b += 1;
            if b < bpr {
                let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
                let xd = x_d[b];
                step_sa!(p0, o0, ri0, x_vec, xd);
                step_sa!(p1, o1, ri1, x_vec, xd);
                step_sa!(p2, o2, ri2, x_vec, xd);
                step_sa!(p3, o3, ri3, x_vec, xd);
                b += 1;
            }
        }
        *out_ptr.add(r) = e0 + o0;
        *out_ptr.add(r + 1) = e1 + o1;
        *out_ptr.add(r + 2) = e2 + o2;
        *out_ptr.add(r + 3) = e3 + o3;
        shard_lhs += ri0 + ri1 + ri2 + ri3;
        r += 4;
    }
    if r < r1 {
        let (sl, ss) = matvec_q8_w8a8_shard_avx2(slice, bpr, r, r1, x_d, x_q, out_ptr, lut, do_abft);
        shard_lhs += sl;
        shard_ssum += ss;
    }
    (shard_lhs, shard_ssum)
}

/// Regrouped GEMM shard (electron 9z experiment): 8 rows share each
/// activation load; f32 lane accumulators rescaled per block with
/// scalar flush every 16 blocks. Faster than the bit-exact lite
/// kernel in batched prefill but regroups float accumulation
/// (long-prompt cosine 0.975 measured in electron 9k): gated to
/// short suffixes in the server and NOT for decode.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_q8_w8a8_gemmrg_avx2(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
) {
    let stride = bpr * 34;
    let base_ptr = slice.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let mut r = r0;
    while r + 8 <= r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut p1 = base_ptr.add((r + 1) * stride);
        let mut p2 = base_ptr.add((r + 2) * stride);
        let mut p3 = base_ptr.add((r + 3) * stride);
        let mut p4 = base_ptr.add((r + 4) * stride);
        let mut p5 = base_ptr.add((r + 5) * stride);
        let mut p6 = base_ptr.add((r + 6) * stride);
        let mut p7 = base_ptr.add((r + 7) * stride);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut a4 = _mm256_setzero_ps();
        let mut a5 = _mm256_setzero_ps();
        let mut a6 = _mm256_setzero_ps();
        let mut a7 = _mm256_setzero_ps();
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut s4, mut s5, mut s6, mut s7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        for b in 0..bpr {
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let xd = x_d[b];

            macro_rules! step_rg {
                ($p:ident, $acc:ident) => {{
                    let dbits = u16::from_le_bytes([*$p, *$p.add(1)]);
                    let w = _mm256_loadu_si256($p.add(2) as *const __m256i);
                    let aw = _mm256_sign_epi8(w, w);
                    let sx = _mm256_sign_epi8(x_vec, w);
                    let partial = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                    let s = _mm256_set1_ps(lut[dbits as usize] * xd);
                    $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(partial), s, $acc);
                    $p = $p.add(34);
                }};
            }

            step_rg!(p0, a0);
            step_rg!(p1, a1);
            step_rg!(p2, a2);
            step_rg!(p3, a3);
            step_rg!(p4, a4);
            step_rg!(p5, a5);
            step_rg!(p6, a6);
            step_rg!(p7, a7);
            if (b + 1) % 16 == 0 {
                s0 += hsum_ps_avx2(a0); a0 = _mm256_setzero_ps();
                s1 += hsum_ps_avx2(a1); a1 = _mm256_setzero_ps();
                s2 += hsum_ps_avx2(a2); a2 = _mm256_setzero_ps();
                s3 += hsum_ps_avx2(a3); a3 = _mm256_setzero_ps();
                s4 += hsum_ps_avx2(a4); a4 = _mm256_setzero_ps();
                s5 += hsum_ps_avx2(a5); a5 = _mm256_setzero_ps();
                s6 += hsum_ps_avx2(a6); a6 = _mm256_setzero_ps();
                s7 += hsum_ps_avx2(a7); a7 = _mm256_setzero_ps();
            }
        }
        *out_ptr.add(r) = s0 + hsum_ps_avx2(a0);
        *out_ptr.add(r + 1) = s1 + hsum_ps_avx2(a1);
        *out_ptr.add(r + 2) = s2 + hsum_ps_avx2(a2);
        *out_ptr.add(r + 3) = s3 + hsum_ps_avx2(a3);
        *out_ptr.add(r + 4) = s4 + hsum_ps_avx2(a4);
        *out_ptr.add(r + 5) = s5 + hsum_ps_avx2(a5);
        *out_ptr.add(r + 6) = s6 + hsum_ps_avx2(a6);
        *out_ptr.add(r + 7) = s7 + hsum_ps_avx2(a7);
        r += 8;
    }
    if r < r1 {
        let _ = matvec_q8_w8a8_shard_avx2(slice, bpr, r, r1, x_d, x_q, out_ptr, lut, false);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn hsum_pd_avx2(v: __m256d) -> f64 {
    let hi = _mm256_extractf128_pd::<1>(v);
    let lo = _mm256_castpd256_pd128(v);
    let s = _mm_add_pd(lo, hi);
    let s = _mm_hadd_pd(s, s);
    let s = _mm_hadd_pd(s, s);
    _mm_cvtsd_f64(s)
}

/// f64-lane GEMM shard: 8 rows share each activation
/// load; exact i32 block dots are converted to f64 lanes, scaled
/// per block, and FMA-accumulated in f64 with one horizontal
/// reduction per row at the end. No per-block f32 rounding, so
/// accumulation is far more accurate than the f32 shard path
/// while avoiding its per-block reductions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_q8_w8a8_gemmf64_avx2(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
) {
    let stride = bpr * 34;
    let base_ptr = slice.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let mut r = r0;
    while r + 8 <= r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut p1 = base_ptr.add((r + 1) * stride);
        let mut p2 = base_ptr.add((r + 2) * stride);
        let mut p3 = base_ptr.add((r + 3) * stride);
        let mut p4 = base_ptr.add((r + 4) * stride);
        let mut p5 = base_ptr.add((r + 5) * stride);
        let mut p6 = base_ptr.add((r + 6) * stride);
        let mut p7 = base_ptr.add((r + 7) * stride);
        let mut a0lo = _mm256_setzero_pd();
        let mut a0hi = _mm256_setzero_pd();
        let mut a1lo = _mm256_setzero_pd();
        let mut a1hi = _mm256_setzero_pd();
        let mut a2lo = _mm256_setzero_pd();
        let mut a2hi = _mm256_setzero_pd();
        let mut a3lo = _mm256_setzero_pd();
        let mut a3hi = _mm256_setzero_pd();
        let mut a4lo = _mm256_setzero_pd();
        let mut a4hi = _mm256_setzero_pd();
        let mut a5lo = _mm256_setzero_pd();
        let mut a5hi = _mm256_setzero_pd();
        let mut a6lo = _mm256_setzero_pd();
        let mut a6hi = _mm256_setzero_pd();
        let mut a7lo = _mm256_setzero_pd();
        let mut a7hi = _mm256_setzero_pd();

        for b in 0..bpr {
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let xd = x_d[b] as f64;

            macro_rules! step_f64 {
                ($p:ident, $alo:ident, $ahi:ident) => {{
                    let dbits = u16::from_le_bytes([*$p, *$p.add(1)]);
                    let w = _mm256_loadu_si256($p.add(2) as *const __m256i);
                    let aw = _mm256_sign_epi8(w, w);
                    let sx = _mm256_sign_epi8(x_vec, w);
                    let partial = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                    let s = _mm256_set1_pd((lut[dbits as usize] as f64) * xd);
                    let lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(partial));
                    let hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(partial));
                    $alo = _mm256_fmadd_pd(lo, s, $alo);
                    $ahi = _mm256_fmadd_pd(hi, s, $ahi);
                    $p = $p.add(34);
                }};
            }

            step_f64!(p0, a0lo, a0hi);
            step_f64!(p1, a1lo, a1hi);
            step_f64!(p2, a2lo, a2hi);
            step_f64!(p3, a3lo, a3hi);
            step_f64!(p4, a4lo, a4hi);
            step_f64!(p5, a5lo, a5hi);
            step_f64!(p6, a6lo, a6hi);
            step_f64!(p7, a7lo, a7hi);
        }
        *out_ptr.add(r) = (hsum_pd_avx2(a0lo) + hsum_pd_avx2(a0hi)) as f32;
        *out_ptr.add(r + 1) = (hsum_pd_avx2(a1lo) + hsum_pd_avx2(a1hi)) as f32;
        *out_ptr.add(r + 2) = (hsum_pd_avx2(a2lo) + hsum_pd_avx2(a2hi)) as f32;
        *out_ptr.add(r + 3) = (hsum_pd_avx2(a3lo) + hsum_pd_avx2(a3hi)) as f32;
        *out_ptr.add(r + 4) = (hsum_pd_avx2(a4lo) + hsum_pd_avx2(a4hi)) as f32;
        *out_ptr.add(r + 5) = (hsum_pd_avx2(a5lo) + hsum_pd_avx2(a5hi)) as f32;
        *out_ptr.add(r + 6) = (hsum_pd_avx2(a6lo) + hsum_pd_avx2(a6hi)) as f32;
        *out_ptr.add(r + 7) = (hsum_pd_avx2(a7lo) + hsum_pd_avx2(a7hi)) as f32;
        r += 8;
    }
    if r < r1 {
        let _ = matvec_q8_w8a8_shard_avx2(slice, bpr, r, r1, x_d, x_q, out_ptr, lut, false);
    }
}

/// Repack a Q8_0 matrix (row-major blocks) into 8-row tiles:
/// [tile][block][8 rows x 34B]. The tail tile is zero-padded
/// (zero scale bits give zero contribution). Load-time layout
/// for the register-blocked GEMM decode kernel.
pub fn repack_q8_tiles(slice: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let bpr = cols / 32;
    let stride = bpr * 34;
    let tiles = rows.div_ceil(8);
    let mut out = vec![0u8; tiles * 8 * stride];
    for (r, chunk) in slice.chunks_exact(stride).enumerate().take(rows) {
        let tile = r / 8;
        let ri = r % 8;
        for b in 0..bpr {
            let src = &chunk[b * 34..(b + 1) * 34];
            let dst_off = ((tile * bpr + b) * 8 + ri) * 34;
            out[dst_off..dst_off + 34].copy_from_slice(src);
        }
    }
    out
}

/// Register-blocked GEMM over repacked 8-row tiles:
/// lane accumulators with 16-block scalar flush (same grouping
/// as `matvec_q8_w8a8_gemmrg_avx2`), but weight blocks stream
/// contiguously per tile instead of 8 strided row streams.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_q8_gemm_rep_avx2(
    repacked: &[u8],
    rows: usize,
    cols: usize,
    bpr: usize,
    range0: usize,
    range1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
) {
    let _ = cols;
    let ones = _mm256_set1_epi16(1);
    let tiles_start = range0 / 8;
    let tiles_end = range1.div_ceil(8).min(rows.div_ceil(8));
    for tile in tiles_start..tiles_end {
        let r0 = tile * 8;
        let nrows = (rows - r0).min(8);
        let tbase = repacked.as_ptr().add(tile * 8 * bpr * 34);
        let mut p0 = tbase;
        let mut p1 = tbase.add(34);
        let mut p2 = tbase.add(68);
        let mut p3 = tbase.add(102);
        let mut p4 = tbase.add(136);
        let mut p5 = tbase.add(170);
        let mut p6 = tbase.add(204);
        let mut p7 = tbase.add(238);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut a4 = _mm256_setzero_ps();
        let mut a5 = _mm256_setzero_ps();
        let mut a6 = _mm256_setzero_ps();
        let mut a7 = _mm256_setzero_ps();
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut s4, mut s5, mut s6, mut s7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for b in 0..bpr {
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let xd = x_d[b];

            macro_rules! step_rep {
                ($p:ident, $acc:ident) => {{
                    let dbits = u16::from_le_bytes([*$p, *$p.add(1)]);
                    let w = _mm256_loadu_si256($p.add(2) as *const __m256i);
                    let aw = _mm256_sign_epi8(w, w);
                    let sx = _mm256_sign_epi8(x_vec, w);
                    let partial = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                    let s = _mm256_set1_ps(lut[dbits as usize] * xd);
                    $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(partial), s, $acc);
                    $p = $p.add(34 * 8);
                }};
            }

            step_rep!(p0, a0);
            step_rep!(p1, a1);
            step_rep!(p2, a2);
            step_rep!(p3, a3);
            step_rep!(p4, a4);
            step_rep!(p5, a5);
            step_rep!(p6, a6);
            step_rep!(p7, a7);
            if (b + 1) % 16 == 0 {
                s0 += hsum_ps_avx2(a0); a0 = _mm256_setzero_ps();
                s1 += hsum_ps_avx2(a1); a1 = _mm256_setzero_ps();
                s2 += hsum_ps_avx2(a2); a2 = _mm256_setzero_ps();
                s3 += hsum_ps_avx2(a3); a3 = _mm256_setzero_ps();
                s4 += hsum_ps_avx2(a4); a4 = _mm256_setzero_ps();
                s5 += hsum_ps_avx2(a5); a5 = _mm256_setzero_ps();
                s6 += hsum_ps_avx2(a6); a6 = _mm256_setzero_ps();
                s7 += hsum_ps_avx2(a7); a7 = _mm256_setzero_ps();
            }
        }
        let accs = [a0, a1, a2, a3, a4, a5, a6, a7];
        let scalars = [s0, s1, s2, s3, s4, s5, s6, s7];
        for ri in 0..nrows {
            let rr = r0 + ri;
            if rr >= range0 && rr < range1 {
                *out_ptr.add(rr) = scalars[ri] + hsum_ps_avx2(accs[ri]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
pub(crate) unsafe fn hsum_ps_avx2(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    _mm_cvtss_f32(s)
}

/// Register-blocked Q8_0 x Q8_0 GEMM shard: 8 weight
/// rows share each activation block load. Accuracy-exact variant:
/// per-block math is identical to the GEMV shard kernel (integer
/// dot, horizontal reduction, scalar scaled accumulate in block
/// order), so outputs are bit-identical; the win is activation-load
/// sharing (8 rows vs 4) plus wider latency hiding. (The earlier
/// f32 lane-accumulator version was faster but regrouping amplified
/// to cos 0.949-0.975 on long prompts: rejected, see integration
/// record 9k.) Tail rows (<8) fall back to the GEMV shard kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn gemm_q8_w8a8_shard_avx2(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
) {
    let stride = bpr * 34;
    let base_ptr = slice.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let mut r = r0;
    while r + 8 <= r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut p1 = base_ptr.add((r + 1) * stride);
        let mut p2 = base_ptr.add((r + 2) * stride);
        let mut p3 = base_ptr.add((r + 3) * stride);
        let mut p4 = base_ptr.add((r + 4) * stride);
        let mut p5 = base_ptr.add((r + 5) * stride);
        let mut p6 = base_ptr.add((r + 6) * stride);
        let mut p7 = base_ptr.add((r + 7) * stride);
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut a4, mut a5, mut a6, mut a7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        for b in 0..bpr {
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let xd = x_d[b];

            macro_rules! step_row {
                ($p:ident, $acc:ident) => {{
                    let dbits = u16::from_le_bytes([*$p, *$p.add(1)]);
                    let w = _mm256_loadu_si256($p.add(2) as *const __m256i);
                    let aw = _mm256_sign_epi8(w, w);
                    let sx = _mm256_sign_epi8(x_vec, w);
                    let d = hsum_i32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones));
                    $acc += (lut[dbits as usize] * xd) * (d as f32);
                    $p = $p.add(34);
                }};
            }

            step_row!(p0, a0);
            step_row!(p1, a1);
            step_row!(p2, a2);
            step_row!(p3, a3);
            step_row!(p4, a4);
            step_row!(p5, a5);
            step_row!(p6, a6);
            step_row!(p7, a7);
        }
        *out_ptr.add(r) = a0;
        *out_ptr.add(r + 1) = a1;
        *out_ptr.add(r + 2) = a2;
        *out_ptr.add(r + 3) = a3;
        *out_ptr.add(r + 4) = a4;
        *out_ptr.add(r + 5) = a5;
        *out_ptr.add(r + 6) = a6;
        *out_ptr.add(r + 7) = a7;
        r += 8;
    }
    if r < r1 {
        let _ = matvec_q8_w8a8_shard_avx2(slice, bpr, r, r1, x_d, x_q, out_ptr, lut, false);
    }
}

/// 4-row unrolled in-register AVX2 `P4_3` matvec (`ZERO` LUT table memory accesses).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_p4_3_shard_avx2(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
    do_abft: bool,
    drop_fine: bool,
) -> (i64, i64) {
    let stride = bpr * 26;
    let base_ptr = slice.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let shuf4 = _mm256_setr_epi8(
        0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
        4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7,
    );
    let m0 = _mm256_set1_epi32(0x0000_0003);
    let m1 = _mm256_set1_epi32(0x0000_0300);
    let m2 = _mm256_set1_epi32(0x0003_0000);
    let m3 = _mm256_set1_epi32(0x0300_0000);
    let bias63 = _mm256_set1_epi8(63);
    let bias60 = _mm256_set1_epi8(60);

    let mut shard_lhs = 0i64;
    let mut shard_ssum = 0i64;

    let mut r = r0;
    while r + 4 <= r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut p1 = base_ptr.add((r + 1) * stride);
        let mut p2 = base_ptr.add((r + 2) * stride);
        let mut p3 = base_ptr.add((r + 3) * stride);
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut ri0 = 0i64;
        let mut ri1 = 0i64;
        let mut ri2 = 0i64;
        let mut ri3 = 0i64;

        for b in 0..bpr {
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let xd = x_d[b];

            macro_rules! step_p4 {
                ($p:ident, $acc:ident, $ri:ident) => {{
                    let dbits = u16::from_le_bytes([*$p, *$p.add(1)]);
                    if do_abft {
                        shard_ssum += dbits as i64;
                    }
                    let w = unpack_p4_3_i8_avx2($p, shuf4, m0, m1, m2, m3, bias63, bias60, drop_fine);
                    let d = hsum_i32_avx2(_mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x_vec, w)),
                        ones,
                    ));
                    $acc += (lut[dbits as usize] * xd) * (d as f32);
                    if do_abft {
                        $ri += d as i64;
                    }
                    $p = $p.add(26);
                }};
            }

            step_p4!(p0, acc0, ri0);
            step_p4!(p1, acc1, ri1);
            step_p4!(p2, acc2, ri2);
            step_p4!(p3, acc3, ri3);
        }
        *out_ptr.add(r) = acc0;
        *out_ptr.add(r + 1) = acc1;
        *out_ptr.add(r + 2) = acc2;
        *out_ptr.add(r + 3) = acc3;
        shard_lhs += ri0 + ri1 + ri2 + ri3;
        r += 4;
    }

    while r < r1 {
        let mut p = base_ptr.add(r * stride);
        let mut acc = 0.0f32;
        let mut ri = 0i64;
        for b in 0..bpr {
            let dbits = u16::from_le_bytes([*p, *p.add(1)]);
            if do_abft {
                shard_ssum += dbits as i64;
            }
            let w = unpack_p4_3_i8_avx2(p, shuf4, m0, m1, m2, m3, bias63, bias60, drop_fine);
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let d = hsum_i32_avx2(_mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x_vec, w)),
                ones,
            ));
            acc += (lut[dbits as usize] * x_d[b]) * (d as f32);
            if do_abft {
                ri += d as i64;
            }
            p = p.add(26);
        }
        *out_ptr.add(r) = acc;
        shard_lhs += ri;
        r += 1;
    }
    (shard_lhs, shard_ssum)
}

/// FP32-activation AVX2+FMA `P4_3` kernel (zero activation quantization loss, matching the FP32 reference path).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_p4_3_f32_shard_avx2(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    x: &[f32],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
) {
    let stride = bpr * 26;
    let base_ptr = slice.as_ptr();
    let x_ptr = x.as_ptr();
    let shuf4 = _mm256_setr_epi8(
        0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
        4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7,
    );
    let m0 = _mm256_set1_epi32(0x0000_0003);
    let m1 = _mm256_set1_epi32(0x0000_0300);
    let m2 = _mm256_set1_epi32(0x0003_0000);
    let m3 = _mm256_set1_epi32(0x0300_0000);
    let bias63 = _mm256_set1_epi8(63);
    let bias60 = _mm256_set1_epi8(60);

    for r in r0..r1 {
        let mut p = base_ptr.add(r * stride);
        let mut row_sum = 0.0f32;
        for b in 0..bpr {
            let dbits = u16::from_le_bytes([*p, *p.add(1)]);
            let d = lut[dbits as usize];
            let w_vec = unpack_p4_3_i8_avx2(p, shuf4, m0, m1, m2, m3, bias63, bias60, false);
            let lo128 = _mm256_castsi256_si128(w_vec);
            let hi128 = _mm256_extracti128_si256::<1>(w_vec);
            let xp = x_ptr.add(b * 32);

            let mut acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128)), _mm256_loadu_ps(xp), _mm256_setzero_ps());
            let lo_hi = _mm_srli_si128::<8>(lo128);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_hi)), _mm256_loadu_ps(xp.add(8)), acc);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128)), _mm256_loadu_ps(xp.add(16)), acc);
            let hi_hi = _mm_srli_si128::<8>(hi128);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_hi)), _mm256_loadu_ps(xp.add(24)), acc);

            row_sum += d * hsum_f32_avx2(acc);
            p = p.add(26);
        }
        *out_ptr.add(r) = row_sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_q8_f32_shard_avx2(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    x: &[f32],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
) {
    let stride = bpr * 34;
    let base_ptr = slice.as_ptr();
    let x_ptr = x.as_ptr();
    for r in r0..r1 {
        let mut p = base_ptr.add(r * stride);
        let mut row_sum = 0.0f32;
        for b in 0..bpr {
            let dbits = u16::from_le_bytes([*p, *p.add(1)]);
            let d = lut[dbits as usize];
            let wp = p.add(2);
            let xp = x_ptr.add(b * 32);
            let mut acc = _mm256_setzero_ps();
            for g in 0..4usize {
                let w8 = _mm_loadl_epi64(wp.add(g * 8) as *const __m128i);
                let wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
                acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(xp.add(g * 8)), acc);
            }
            row_sum += d * hsum_f32_avx2(acc);
            p = p.add(34);
        }
        *out_ptr.add(r) = row_sum;
    }
}

#[inline(always)]
pub fn dot_i8_block32(w_ptr: *const i8, x_ptr: *const i8, avx2: bool) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        return unsafe {
            let w = _mm256_loadu_si256(w_ptr as *const __m256i);
            let x = _mm256_loadu_si256(x_ptr as *const __m256i);
            hsum_i32_avx2(_mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w)),
                _mm256_set1_epi16(1),
            ))
        };
    }
    let w = unsafe { &*(w_ptr as *const [i8; 32]) };
    let x = unsafe { &*(x_ptr as *const [i8; 32]) };
    dot_i8_block32_scalar(w, x)
}

#[inline(always)]
pub fn dot_q8_f32_block32(blk34: &[u8], xb: &[f32], avx2_fma: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma {
        return unsafe { dot_q8_f32_block32_avx2(blk34.as_ptr(), xb.as_ptr()) };
    }
    let d = f16_to_f32(u16::from_le_bytes([blk34[0], blk34[1]]));
    let mut acc = 0.0f32;
    for k in 0..32 {
        acc += ((blk34[2 + k] as i8) as f32) * xb[k];
    }
    d * acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn dot_q8_f32_block32_avx2(blk34: *const u8, xb: *const f32) -> f32 {
    let d = f16_to_f32(u16::from_le_bytes([*blk34, *blk34.add(1)]));
    let wp = blk34.add(2);
    let mut acc = _mm256_setzero_ps();
    for g in 0..4usize {
        let w8 = _mm_loadl_epi64(wp.add(g * 8) as *const __m128i);
        let wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
        acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(xb.add(g * 8)), acc);
    }
    d * hsum_f32_avx2(acc)
}

#[inline(always)]
pub fn dot_p4_3_q8_block32(blk26: &[u8], x_i8: &[i8; 32], drop_fine: bool, avx2: bool) -> i32 {
    let mut q_buf = [0i8; 32];
    for j in 0..8 {
        let d2 = &P4_DIGIT_LUT[blk26[2 + j] as usize];
        let d1 = &P4_DIGIT_LUT[blk26[10 + j] as usize];
        let d0 = if drop_fine { &[0i8; 4] } else { &P4_DIGIT_LUT[blk26[18 + j] as usize] };
        let base = j * 4;
        q_buf[base] = 16 * d2[0] + 4 * d1[0] + d0[0];
        q_buf[base + 1] = 16 * d2[1] + 4 * d1[1] + d0[1];
        q_buf[base + 2] = 16 * d2[2] + 4 * d1[2] + d0[2];
        q_buf[base + 3] = 16 * d2[3] + 4 * d1[3] + d0[3];
    }
    dot_i8_block32(q_buf.as_ptr(), x_i8.as_ptr(), avx2)
}

#[inline(always)]
pub fn dot_p4_2_q8_block32(blk18: &[u8], x_i8: &[i8; 32], coarse_only: bool, avx2: bool) -> i32 {
    let mut q_buf = [0i8; 32];
    for j in 0..8 {
        let d1 = &P4_DIGIT_LUT[blk18[2 + j] as usize];
        let d0 = if coarse_only { &[0i8; 4] } else { &P4_DIGIT_LUT[blk18[10 + j] as usize] };
        let base = j * 4;
        q_buf[base] = 4 * d1[0] + d0[0];
        q_buf[base + 1] = 4 * d1[1] + d0[1];
        q_buf[base + 2] = 4 * d1[2] + d0[2];
        q_buf[base + 3] = 4 * d1[3] + d0[3];
    }
    dot_i8_block32(q_buf.as_ptr(), x_i8.as_ptr(), avx2)
}

#[inline(always)]
pub fn dot_i8_f32_head(k_q8: &[i8], k_sc: &[f32], qh: &[f32], avx2_fma: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma && qh.len() % 32 == 0 {
        return unsafe { dot_i8_f32_head_avx2(k_q8.as_ptr(), k_sc.as_ptr(), qh.as_ptr(), qh.len() / 32) };
    }
    let mut acc = 0.0f32;
    for b in 0..(qh.len() / 32) {
        let mut s = 0.0f32;
        let ko = b * 32;
        for k in 0..32 {
            s += (k_q8[ko + k] as f32) * qh[ko + k];
        }
        acc += k_sc[b] * s;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn dot_i8_f32_head_avx2(k_q8: *const i8, k_sc: *const f32, qh: *const f32, nb: usize) -> f32 {
    let mut total = 0.0f32;
    for b in 0..nb {
        let kp = k_q8.add(b * 32);
        let qp = qh.add(b * 32);
        let mut acc = _mm256_setzero_ps();
        for g in 0..4usize {
            let w8 = _mm_loadl_epi64(kp.add(g * 8) as *const __m128i);
            let wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
            acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(qp.add(g * 8)), acc);
        }
        total += *k_sc.add(b) * hsum_f32_avx2(acc);
    }
    total
}

#[inline(always)]
pub fn dot_f32_slice(a: &[f32], b: &[f32], avx2_fma: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma && a.len() % 8 == 0 {
        return unsafe { dot_f32_avx2(a.as_ptr(), b.as_ptr(), a.len()) };
    }
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i < n {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc);
        i += 8;
    }
    hsum_f32_avx2(acc)
}

// ---------------------------------------------------------------------------
// Core: Multi-token Q8_0 prefill tile + Q4_0 / Q5_0 / Q4_K / Q6_K kernels
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matmat_q8_w8a8_tile_tk<const TK: usize>(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    xd_base: *const f32,
    xq_base: *const [i8; 32],
    out_base: *mut f32,
    out_stride: usize,
    lut: &[f32; 65536],
) {
    let stride = bpr * 34;
    let base_ptr = slice.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let mut r = r0;
    while r + 2 <= r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut p1 = base_ptr.add((r + 1) * stride);
        let mut a0 = [_mm256_setzero_ps(); TK];
        let mut a1 = [_mm256_setzero_ps(); TK];
        let mut s0 = [0.0f32; TK];
        let mut s1 = [0.0f32; TK];
        for b in 0..bpr {
            let db0 = u16::from_le_bytes([*p0, *p0.add(1)]);
            let db1 = u16::from_le_bytes([*p1, *p1.add(1)]);
            let dw0 = lut[db0 as usize];
            let dw1 = lut[db1 as usize];
            let w0 = _mm256_loadu_si256(p0.add(2) as *const __m256i);
            let w1 = _mm256_loadu_si256(p1.add(2) as *const __m256i);
            let aw0 = _mm256_sign_epi8(w0, w0);
            let aw1 = _mm256_sign_epi8(w1, w1);
            for t in 0..TK {
                let x_vec = _mm256_loadu_si256((*xq_base.add(t * bpr + b)).as_ptr() as *const __m256i);
                let xd = *xd_base.add(t * bpr + b);
                let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x_vec, w0)), ones);
                let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x_vec, w1)), ones);
                a0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(dw0 * xd), a0[t]);
                a1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(dw1 * xd), a1[t]);
            }
            p0 = p0.add(34);
            p1 = p1.add(34);
            if (b + 1) % 16 == 0 {
                for t in 0..TK {
                    s0[t] += hsum_ps_avx2(a0[t]);
                    a0[t] = _mm256_setzero_ps();
                    s1[t] += hsum_ps_avx2(a1[t]);
                    a1[t] = _mm256_setzero_ps();
                }
            }
        }
        for t in 0..TK {
            *out_base.add(t * out_stride + r) = s0[t] + hsum_ps_avx2(a0[t]);
            *out_base.add(t * out_stride + r + 1) = s1[t] + hsum_ps_avx2(a1[t]);
        }
        r += 2;
    }
    while r < r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut a0 = [_mm256_setzero_ps(); TK];
        let mut s0 = [0.0f32; TK];
        for b in 0..bpr {
            let db0 = u16::from_le_bytes([*p0, *p0.add(1)]);
            let dw0 = lut[db0 as usize];
            let w0 = _mm256_loadu_si256(p0.add(2) as *const __m256i);
            let aw0 = _mm256_sign_epi8(w0, w0);
            for t in 0..TK {
                let x_vec = _mm256_loadu_si256((*xq_base.add(t * bpr + b)).as_ptr() as *const __m256i);
                let xd = *xd_base.add(t * bpr + b);
                let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x_vec, w0)), ones);
                a0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(dw0 * xd), a0[t]);
            }
            p0 = p0.add(34);
            if (b + 1) % 16 == 0 {
                for t in 0..TK {
                    s0[t] += hsum_ps_avx2(a0[t]);
                    a0[t] = _mm256_setzero_ps();
                }
            }
        }
        for t in 0..TK {
            *out_base.add(t * out_stride + r) = s0[t] + hsum_ps_avx2(a0[t]);
        }
        r += 1;
    }
}

/// Multi-token W8A8 Q8_0 tile kernel for prefill: shares each weight row
/// load across up to 4 tokens in registers (`2 rows x 4 tokens` = 8 YMM accumulators).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matmat_q8_w8a8_tile_avx2(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    t_count: usize,
    xd_all: &[f32],
    xq_all: &[[i8; 32]],
    out_base: *mut f32,
    out_stride: usize,
    lut: &[f32; 65536],
) {
    let mut tb = 0usize;
    while tb < t_count {
        let tk = (t_count - tb).min(4);
        let xd_ptr = xd_all.as_ptr().add(tb * bpr);
        let xq_ptr = xq_all.as_ptr().add(tb * bpr);
        let yb = out_base.add(tb * out_stride);
        match tk {
            4 => matmat_q8_w8a8_tile_tk::<4>(slice, bpr, r0, r1, xd_ptr, xq_ptr, yb, out_stride, lut),
            3 => matmat_q8_w8a8_tile_tk::<3>(slice, bpr, r0, r1, xd_ptr, xq_ptr, yb, out_stride, lut),
            2 => matmat_q8_w8a8_tile_tk::<2>(slice, bpr, r0, r1, xd_ptr, xq_ptr, yb, out_stride, lut),
            _ => {
                let xd = &xd_all[tb * bpr..(tb + 1) * bpr];
                let xq = &xq_all[tb * bpr..(tb + 1) * bpr];
                matvec_q8_w8a8_gemmrg_avx2(slice, bpr, r0, r1, xd, xq, yb, lut);
            }
        }
        tb += tk;
    }
}

#[inline(always)]
pub fn dot_q4_0_q8_block32(blk18: &[u8], x_q: &[i8; 32], x_d: f32, x_sum32: i32) -> f32 {
    let d = f16_to_f32(u16::from_le_bytes([blk18[0], blk18[1]]));
    let mut sumi = 0i32;
    for j in 0..16 {
        let q = blk18[2 + j];
        sumi += ((q & 0x0F) as i32) * (x_q[j] as i32);
        sumi += ((q >> 4) as i32) * (x_q[j + 16] as i32);
    }
    d * x_d * ((sumi - 8 * x_sum32) as f32)
}

#[inline(always)]
pub fn dot_q5_0_q8_block32(blk22: &[u8], x_q: &[i8; 32], x_d: f32, x_sum32: i32) -> f32 {
    let d = f16_to_f32(u16::from_le_bytes([blk22[0], blk22[1]]));
    let qh = u32::from_le_bytes([blk22[2], blk22[3], blk22[4], blk22[5]]);
    let mut sumi = 0i32;
    for j in 0..16 {
        let q = blk22[6 + j];
        let xh0 = (((qh >> j) & 1) << 4) as i32;
        let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
        sumi += (((q & 0x0F) as i32) | xh0) * (x_q[j] as i32);
        sumi += (((q >> 4) as i32) | xh1) * (x_q[j + 16] as i32);
    }
    d * x_d * ((sumi - 16 * x_sum32) as f32)
}

#[inline(always)]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[inline(always)]
pub fn dot_q4_k_q8_block256(
    blk144: &[u8],
    x_q: &[[i8; 32]],
    x_d: &[f32],
    x_sum32: &[i32],
) -> f32 {
    let d = f16_to_f32(u16::from_le_bytes([blk144[0], blk144[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([blk144[2], blk144[3]]));
    let scales = &blk144[4..16];
    let qs = &blk144[16..144];
    let mut sumf = 0.0f32;
    let mut sum_min = 0.0f32;
    for n in 0..4usize {
        let is = 2 * n;
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let qn = &qs[n * 32..n * 32 + 32];
        let x0 = &x_q[is];
        let x1 = &x_q[is + 1];
        let mut s0 = 0i32;
        let mut s1 = 0i32;
        for l in 0..32 {
            s0 += ((qn[l] & 0x0F) as i32) * (x0[l] as i32);
            s1 += ((qn[l] >> 4) as i32) * (x1[l] as i32);
        }
        sumf += (d * (sc1 as f32) * x_d[is]) * (s0 as f32)
            + (d * (sc2 as f32) * x_d[is + 1]) * (s1 as f32);
        sum_min += ((m1 as f32) * x_d[is] * (x_sum32[is] as f32))
            + ((m2 as f32) * x_d[is + 1] * (x_sum32[is + 1] as f32));
    }
    sumf - dmin * sum_min
}

#[inline(always)]
pub fn dot_q6_k_q8_block256(
    blk210: &[u8],
    x_q: &[[i8; 32]],
    x_d: &[f32],
    x_sum16: &[i32],
) -> f32 {
    let ql = &blk210[0..128];
    let qh = &blk210[128..192];
    let sc = &blk210[192..208];
    let d = f16_to_f32(u16::from_le_bytes([blk210[208], blk210[209]]));
    let mut sumf = 0.0f32;
    let mut sum_corr = 0.0f32;
    for n in 0..2usize {
        let qln = &ql[n * 64..n * 64 + 64];
        let qhn = &qh[n * 32..n * 32 + 32];
        let scn = &sc[n * 8..n * 8 + 8];
        let xb = n * 4;
        let mut s1_lo = 0i32;
        let mut s1_hi = 0i32;
        let mut s2_lo = 0i32;
        let mut s2_hi = 0i32;
        let mut s3_lo = 0i32;
        let mut s3_hi = 0i32;
        let mut s4_lo = 0i32;
        let mut s4_hi = 0i32;
        for l in 0..16 {
            let h = qhn[l];
            let q1 = ((qln[l] & 0x0F) | (((h >> 0) & 3) << 4)) as i32;
            let q2 = ((qln[l + 32] & 0x0F) | (((h >> 2) & 3) << 4)) as i32;
            let q3 = ((qln[l] >> 4) | (((h >> 4) & 3) << 4)) as i32;
            let q4 = ((qln[l + 32] >> 4) | (((h >> 6) & 3) << 4)) as i32;
            s1_lo += q1 * (x_q[xb][l] as i32);
            s2_lo += q2 * (x_q[xb + 1][l] as i32);
            s3_lo += q3 * (x_q[xb + 2][l] as i32);
            s4_lo += q4 * (x_q[xb + 3][l] as i32);
        }
        for l in 16..32 {
            let h = qhn[l];
            let q1 = ((qln[l] & 0x0F) | (((h >> 0) & 3) << 4)) as i32;
            let q2 = ((qln[l + 32] & 0x0F) | (((h >> 2) & 3) << 4)) as i32;
            let q3 = ((qln[l] >> 4) | (((h >> 4) & 3) << 4)) as i32;
            let q4 = ((qln[l + 32] >> 4) | (((h >> 6) & 3) << 4)) as i32;
            s1_hi += q1 * (x_q[xb][l] as i32);
            s2_hi += q2 * (x_q[xb + 1][l] as i32);
            s3_hi += q3 * (x_q[xb + 2][l] as i32);
            s4_hi += q4 * (x_q[xb + 3][l] as i32);
        }
        let sc0 = (scn[0] as i8) as i32;
        let sc1 = (scn[1] as i8) as i32;
        let sc2 = (scn[2] as i8) as i32;
        let sc3 = (scn[3] as i8) as i32;
        let sc4 = (scn[4] as i8) as i32;
        let sc5 = (scn[5] as i8) as i32;
        let sc6 = (scn[6] as i8) as i32;
        let sc7 = (scn[7] as i8) as i32;

        sumf += d * x_d[xb] * ((sc0 * s1_lo + sc1 * s1_hi) as f32)
            + d * x_d[xb + 1] * ((sc2 * s2_lo + sc3 * s2_hi) as f32)
            + d * x_d[xb + 2] * ((sc4 * s3_lo + sc5 * s3_hi) as f32)
            + d * x_d[xb + 3] * ((sc6 * s4_lo + sc7 * s4_hi) as f32);

        let sb = xb * 2;
        sum_corr += d * 32.0 * (
            x_d[xb] * ((sc0 * x_sum16[sb] + sc1 * x_sum16[sb + 1]) as f32)
            + x_d[xb + 1] * ((sc2 * x_sum16[sb + 2] + sc3 * x_sum16[sb + 3]) as f32)
            + x_d[xb + 2] * ((sc4 * x_sum16[sb + 4] + sc5 * x_sum16[sb + 5]) as f32)
            + x_d[xb + 3] * ((sc6 * x_sum16[sb + 6] + sc7 * x_sum16[sb + 7]) as f32)
        );
    }
    sumf - sum_corr
}

/// 4-row single-hsum AVX2+FMA Q5_0 W8A8 matvec kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_q5_0_w8a8_avx2(
    slice: &[u8],
    bpr: usize,
    r0: usize,
    r1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    x_sum32: &[i32],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
) {
    let stride = bpr * 22;
    let base_ptr = slice.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let m0f = _mm_set1_epi8(0x0F);
    let m10 = _mm256_set1_epi8(0x10);
    let shuf_qh = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bit_masks = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8,
        1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8,
    );

    let mut r = r0;
    while r + 4 <= r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut p1 = base_ptr.add((r + 1) * stride);
        let mut p2 = base_ptr.add((r + 2) * stride);
        let mut p3 = base_ptr.add((r + 3) * stride);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        let mut c2 = 0.0f32;
        let mut c3 = 0.0f32;

        for b in 0..bpr {
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let xd = x_d[b];
            let xcb = 16.0 * xd * (x_sum32[b] as f32);

            macro_rules! step_q5 {
                ($p:ident, $acc:ident, $c:ident) => {{
                    let dbits = u16::from_le_bytes([*$p, *$p.add(1)]);
                    let dw = lut[dbits as usize];
                    let qh = i32::from_le_bytes([*$p.add(2), *$p.add(3), *$p.add(4), *$p.add(5)]);
                    let qh_b = _mm256_shuffle_epi8(_mm256_set1_epi32(qh), shuf_qh);
                    let hi_b = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_b, bit_masks), bit_masks), m10);
                    let raw = _mm_loadu_si128($p.add(6) as *const __m128i);
                    let lo = _mm_and_si128(raw, m0f);
                    let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), m0f);
                    let q5 = _mm256_or_si256(_mm256_set_m128i(hi, lo), hi_b);
                    let d32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, x_vec), ones);
                    $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_set1_ps(dw * xd), $acc);
                    $c += dw * xcb;
                    $p = $p.add(22);
                }};
            }

            step_q5!(p0, acc0, c0);
            step_q5!(p1, acc1, c1);
            step_q5!(p2, acc2, c2);
            step_q5!(p3, acc3, c3);
        }
        *out_ptr.add(r) = hsum_ps_avx2(acc0) - c0;
        *out_ptr.add(r + 1) = hsum_ps_avx2(acc1) - c1;
        *out_ptr.add(r + 2) = hsum_ps_avx2(acc2) - c2;
        *out_ptr.add(r + 3) = hsum_ps_avx2(acc3) - c3;
        r += 4;
    }

    while r < r1 {
        let mut p = base_ptr.add(r * stride);
        let mut acc = _mm256_setzero_ps();
        let mut c = 0.0f32;
        for b in 0..bpr {
            let dbits = u16::from_le_bytes([*p, *p.add(1)]);
            let dw = lut[dbits as usize];
            let qh = i32::from_le_bytes([*p.add(2), *p.add(3), *p.add(4), *p.add(5)]);
            let qh_b = _mm256_shuffle_epi8(_mm256_set1_epi32(qh), shuf_qh);
            let hi_b = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_b, bit_masks), bit_masks), m10);
            let raw = _mm_loadu_si128(p.add(6) as *const __m128i);
            let lo = _mm_and_si128(raw, m0f);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), m0f);
            let q5 = _mm256_or_si256(_mm256_set_m128i(hi, lo), hi_b);
            let x_vec = _mm256_loadu_si256(x_q[b].as_ptr() as *const __m256i);
            let xd = x_d[b];
            let d32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, x_vec), ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_set1_ps(dw * xd), acc);
            c += dw * (16.0 * xd * (x_sum32[b] as f32));
            p = p.add(22);
        }
        *out_ptr.add(r) = hsum_ps_avx2(acc) - c;
        r += 1;
    }
}

/// 2-row single-hsum AVX2+FMA Q4_K W8A8 matvec kernel (super-blocks of 256).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_q4_k_w8a8_avx2(
    slice: &[u8],
    sbpr: usize,
    r0: usize,
    r1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    x_sum32: &[i32],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
) {
    let stride = sbpr * 144;
    let base_ptr = slice.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let m0f = _mm256_set1_epi8(0x0F);

    let mut r = r0;
    while r + 2 <= r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut p1 = base_ptr.add((r + 1) * stride);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;

        for b in 0..sbpr {
            let d0 = lut[u16::from_le_bytes([*p0, *p0.add(1)]) as usize];
            let dmin0 = lut[u16::from_le_bytes([*p0.add(2), *p0.add(3)]) as usize];
            let sc_buf0 = std::slice::from_raw_parts(p0.add(4), 12);
            let d1 = lut[u16::from_le_bytes([*p1, *p1.add(1)]) as usize];
            let dmin1 = lut[u16::from_le_bytes([*p1.add(2), *p1.add(3)]) as usize];
            let sc_buf1 = std::slice::from_raw_parts(p1.add(4), 12);
            let mut msum0 = 0.0f32;
            let mut msum1 = 0.0f32;

            for n in 0..4usize {
                let is = 2 * n;
                let xb = b * 8 + is;
                let x_ev = _mm256_loadu_si256(x_q[xb].as_ptr() as *const __m256i);
                let x_od = _mm256_loadu_si256(x_q[xb + 1].as_ptr() as *const __m256i);
                let xd_ev = x_d[xb];
                let xd_od = x_d[xb + 1];
                let xs_ev = xd_ev * (x_sum32[xb] as f32);
                let xs_od = xd_od * (x_sum32[xb + 1] as f32);

                let (s0a, m0a) = get_scale_min_k4(is, sc_buf0);
                let (s0b, m0b) = get_scale_min_k4(is + 1, sc_buf0);
                let raw0 = _mm256_loadu_si256(p0.add(16 + n * 32) as *const __m256i);
                let q0a = _mm256_and_si256(raw0, m0f);
                let q0b = _mm256_and_si256(_mm256_srli_epi16::<4>(raw0), m0f);
                let dot0a = _mm256_madd_epi16(_mm256_maddubs_epi16(q0a, x_ev), ones);
                let dot0b = _mm256_madd_epi16(_mm256_maddubs_epi16(q0b, x_od), ones);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot0a), _mm256_set1_ps(d0 * (s0a as f32) * xd_ev), acc0);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot0b), _mm256_set1_ps(d0 * (s0b as f32) * xd_od), acc0);
                msum0 += (m0a as f32) * xs_ev + (m0b as f32) * xs_od;

                let (s1a, m1a) = get_scale_min_k4(is, sc_buf1);
                let (s1b, m1b) = get_scale_min_k4(is + 1, sc_buf1);
                let raw1 = _mm256_loadu_si256(p1.add(16 + n * 32) as *const __m256i);
                let q1a = _mm256_and_si256(raw1, m0f);
                let q1b = _mm256_and_si256(_mm256_srli_epi16::<4>(raw1), m0f);
                let dot1a = _mm256_madd_epi16(_mm256_maddubs_epi16(q1a, x_ev), ones);
                let dot1b = _mm256_madd_epi16(_mm256_maddubs_epi16(q1b, x_od), ones);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot1a), _mm256_set1_ps(d1 * (s1a as f32) * xd_ev), acc1);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot1b), _mm256_set1_ps(d1 * (s1b as f32) * xd_od), acc1);
                msum1 += (m1a as f32) * xs_ev + (m1b as f32) * xs_od;
            }
            c0 += dmin0 * msum0;
            c1 += dmin1 * msum1;
            p0 = p0.add(144);
            p1 = p1.add(144);
        }
        *out_ptr.add(r) = hsum_ps_avx2(acc0) - c0;
        *out_ptr.add(r + 1) = hsum_ps_avx2(acc1) - c1;
        r += 2;
    }

    while r < r1 {
        let mut p = base_ptr.add(r * stride);
        let mut acc = _mm256_setzero_ps();
        let mut c = 0.0f32;
        for b in 0..sbpr {
            let d = lut[u16::from_le_bytes([*p, *p.add(1)]) as usize];
            let dmin = lut[u16::from_le_bytes([*p.add(2), *p.add(3)]) as usize];
            let sc_buf = std::slice::from_raw_parts(p.add(4), 12);
            let mut msum = 0.0f32;
            for n in 0..4usize {
                let is = 2 * n;
                let xb = b * 8 + is;
                let x_ev = _mm256_loadu_si256(x_q[xb].as_ptr() as *const __m256i);
                let x_od = _mm256_loadu_si256(x_q[xb + 1].as_ptr() as *const __m256i);
                let (sa, ma) = get_scale_min_k4(is, sc_buf);
                let (sb, mb) = get_scale_min_k4(is + 1, sc_buf);
                let raw = _mm256_loadu_si256(p.add(16 + n * 32) as *const __m256i);
                let qa = _mm256_and_si256(raw, m0f);
                let qb = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), m0f);
                let dota = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, x_ev), ones);
                let dotb = _mm256_madd_epi16(_mm256_maddubs_epi16(qb, x_od), ones);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dota), _mm256_set1_ps(d * (sa as f32) * x_d[xb]), acc);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dotb), _mm256_set1_ps(d * (sb as f32) * x_d[xb + 1]), acc);
                msum += (ma as f32) * x_d[xb] * (x_sum32[xb] as f32)
                    + (mb as f32) * x_d[xb + 1] * (x_sum32[xb + 1] as f32);
            }
            c += dmin * msum;
            p = p.add(144);
        }
        *out_ptr.add(r) = hsum_ps_avx2(acc) - c;
        r += 1;
    }
}

/// 2-row single-hsum AVX2+FMA Q6_K W8A8 matvec kernel (super-blocks of 256).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn matvec_q6_k_w8a8_avx2(
    slice: &[u8],
    sbpr: usize,
    r0: usize,
    r1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    x_sum16: &[i32],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
) {
    let stride = sbpr * 210;
    let base_ptr = slice.as_ptr();
    let m0f = _mm256_set1_epi8(0x0F);
    let m03 = _mm256_set1_epi8(0x03);
    let m0c = _mm256_set1_epi8(0x0C);
    let m30 = _mm256_set1_epi8(0x30);
    let mc0 = _mm256_set1_epi8(-64i8); // 0xC0

    let mut r = r0;
    while r + 2 <= r1 {
        let mut p0 = base_ptr.add(r * stride);
        let mut p1 = base_ptr.add((r + 1) * stride);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;

        for b in 0..sbpr {
            let d0 = lut[u16::from_le_bytes([*p0.add(208), *p0.add(209)]) as usize];
            let d1 = lut[u16::from_le_bytes([*p1.add(208), *p1.add(209)]) as usize];
            let mut corr0 = 0.0f32;
            let mut corr1 = 0.0f32;

            for n in 0..2usize {
                let xb = b * 8 + n * 4;
                let x0 = _mm256_loadu_si256(x_q[xb].as_ptr() as *const __m256i);
                let x1 = _mm256_loadu_si256(x_q[xb + 1].as_ptr() as *const __m256i);
                let x2 = _mm256_loadu_si256(x_q[xb + 2].as_ptr() as *const __m256i);
                let x3 = _mm256_loadu_si256(x_q[xb + 3].as_ptr() as *const __m256i);

                macro_rules! half_q6 {
                    ($p:ident, $d:expr, $acc:ident, $corr:ident) => {{
                        let qln = $p.add(n * 64);
                        let qhn = $p.add(128 + n * 32);
                        let scn = $p.add(192 + n * 8);
                        let ql_lo = _mm256_loadu_si256(qln as *const __m256i);
                        let ql_hi = _mm256_loadu_si256(qln.add(32) as *const __m256i);
                        let qhv = _mm256_loadu_si256(qhn as *const __m256i);

                        let q_a = _mm256_or_si256(_mm256_and_si256(ql_lo, m0f), _mm256_slli_epi16::<4>(_mm256_and_si256(qhv, m03)));
                        let q_b = _mm256_or_si256(_mm256_and_si256(ql_hi, m0f), _mm256_slli_epi16::<2>(_mm256_and_si256(qhv, m0c)));
                        let q_c = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql_lo), m0f), _mm256_and_si256(qhv, m30));
                        let q_d = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql_hi), m0f), _mm256_srli_epi16::<2>(_mm256_and_si256(qhv, mc0)));

                        macro_rules! sub_q6 {
                            ($qv:expr, $xv:expr, $s_idx:expr, $xb_idx:expr) => {{
                                let se = (*scn.add($s_idx) as i8) as i32;
                                let so = (*scn.add($s_idx + 1) as i8) as i32;
                                let scv = _mm256_set_m128i(_mm_set1_epi16(so as i16), _mm_set1_epi16(se as i16));
                                let p16 = _mm256_maddubs_epi16($qv, $xv);
                                let d32 = _mm256_madd_epi16(p16, scv);
                                let xd = x_d[$xb_idx];
                                $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_set1_ps($d * xd), $acc);
                                let sb = $xb_idx * 2;
                                $corr += xd * ((se * x_sum16[sb] + so * x_sum16[sb + 1]) as f32);
                            }};
                        }

                        sub_q6!(q_a, x0, 0, xb);
                        sub_q6!(q_b, x1, 2, xb + 1);
                        sub_q6!(q_c, x2, 4, xb + 2);
                        sub_q6!(q_d, x3, 6, xb + 3);
                    }};
                }

                half_q6!(p0, d0, acc0, corr0);
                half_q6!(p1, d1, acc1, corr1);
            }
            c0 += d0 * 32.0 * corr0;
            c1 += d1 * 32.0 * corr1;
            p0 = p0.add(210);
            p1 = p1.add(210);
        }
        *out_ptr.add(r) = hsum_ps_avx2(acc0) - c0;
        *out_ptr.add(r + 1) = hsum_ps_avx2(acc1) - c1;
        r += 2;
    }

    while r < r1 {
        let mut p = base_ptr.add(r * stride);
        let mut acc = _mm256_setzero_ps();
        let mut c = 0.0f32;
        for b in 0..sbpr {
            let d = lut[u16::from_le_bytes([*p.add(208), *p.add(209)]) as usize];
            let mut corr = 0.0f32;
            for n in 0..2usize {
                let xb = b * 8 + n * 4;
                let qln = p.add(n * 64);
                let qhn = p.add(128 + n * 32);
                let scn = p.add(192 + n * 8);
                let ql_lo = _mm256_loadu_si256(qln as *const __m256i);
                let ql_hi = _mm256_loadu_si256(qln.add(32) as *const __m256i);
                let qhv = _mm256_loadu_si256(qhn as *const __m256i);

                let q_a = _mm256_or_si256(_mm256_and_si256(ql_lo, m0f), _mm256_slli_epi16::<4>(_mm256_and_si256(qhv, m03)));
                let q_b = _mm256_or_si256(_mm256_and_si256(ql_hi, m0f), _mm256_slli_epi16::<2>(_mm256_and_si256(qhv, m0c)));
                let q_c = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql_lo), m0f), _mm256_and_si256(qhv, m30));
                let q_d = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql_hi), m0f), _mm256_srli_epi16::<2>(_mm256_and_si256(qhv, mc0)));

                let x_arr = [
                    _mm256_loadu_si256(x_q[xb].as_ptr() as *const __m256i),
                    _mm256_loadu_si256(x_q[xb + 1].as_ptr() as *const __m256i),
                    _mm256_loadu_si256(x_q[xb + 2].as_ptr() as *const __m256i),
                    _mm256_loadu_si256(x_q[xb + 3].as_ptr() as *const __m256i),
                ];
                let q_arr = [q_a, q_b, q_c, q_d];
                for j in 0..4 {
                    let se = (*scn.add(j * 2) as i8) as i32;
                    let so = (*scn.add(j * 2 + 1) as i8) as i32;
                    let scv = _mm256_set_m128i(_mm_set1_epi16(so as i16), _mm_set1_epi16(se as i16));
                    let p16 = _mm256_maddubs_epi16(q_arr[j], x_arr[j]);
                    let d32 = _mm256_madd_epi16(p16, scv);
                    let xd = x_d[xb + j];
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_set1_ps(d * xd), acc);
                    let sb = (xb + j) * 2;
                    corr += xd * ((se * x_sum16[sb] + so * x_sum16[sb + 1]) as f32);
                }
            }
            c += d * 32.0 * corr;
            p = p.add(210);
        }
        *out_ptr.add(r) = hsum_ps_avx2(acc) - c;
        r += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "x86_64")]
    use crate::f16::f16_lut;

    #[test]
    fn simd_dot_q8_q8_bit_exact_including_i8_min() {
        let avx2 = has_avx2_fma();
        let mut w = [0i8; 32];
        let mut x = [0i8; 32];
        for i in 0..32 {
            w[i] = if i % 4 == 0 { -128 } else { ((i as i32 * 37) % 255 - 127) as i8 };
            x[i] = (((i as i32 * 53) % 255) - 127) as i8;
        }
        assert_eq!(dot_i8_block32_scalar(&w, &x), dot_i8_block32(w.as_ptr(), x.as_ptr(), avx2));
        let w_max = [-128i8; 32];
        let x_pos = [127i8; 32];
        let x_neg = [-127i8; 32];
        assert_eq!(dot_i8_block32_scalar(&w_max, &x_pos), dot_i8_block32(w_max.as_ptr(), x_pos.as_ptr(), avx2));
        assert_eq!(dot_i8_block32_scalar(&w_max, &x_neg), dot_i8_block32(w_max.as_ptr(), x_neg.as_ptr(), avx2));
    }

    #[test]
    fn simd_dot_p4_2_bit_exact_against_scalar() {
        let mut blk = [0u8; 18];
        for j in 0..8 {
            blk[2 + j] = ((j * 43 + 7) & 0xFF) as u8;
            blk[10 + j] = ((j * 97 + 19) & 0xFF) as u8;
        }
        let mut x = [0i8; 32];
        for i in 0..32 {
            x[i] = (((i as i32 * 29) % 255) - 127) as i8;
        }
        for coarse_only in [false, true] {
            let mut scalar_sum = 0i32;
            for k in 0..32 {
                let d1 = (((blk[2 + k / 4] >> ((k % 4) * 2)) & 3) as i32) * 2 - 3;
                let d0 = (((blk[10 + k / 4] >> ((k % 4) * 2)) & 3) as i32) * 2 - 3;
                let q = if coarse_only { 4 * d1 } else { 4 * d1 + d0 };
                scalar_sum += q * (x[k] as i32);
            }
            assert_eq!(scalar_sum, dot_p4_2_q8_block32(&blk, &x, coarse_only, false));
            assert_eq!(scalar_sum, dot_p4_2_q8_block32(&blk, &x, coarse_only, true));
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_dot_p4_3_bit_exact_against_scalar() {
        // Test 5 rows x 2 blocks (64 cols) so BOTH 4-row unroll AND remainder row are verified!
        let rows = 5usize;
        let bpr = 2usize;
        let mut slab = vec![0u8; rows * bpr * 26];
        let mut x_f32 = [0.0f32; 64];
        let mut x_q = [[0i8; 32]; 2];
        for i in 0..64 {
            x_f32[i] = ((i as f32) - 31.5) * 0.05;
            x_q[i / 32][i % 32] = (((i as i32 * 41) % 255) - 127) as i8;
        }
        for r in 0..rows {
            for b in 0..bpr {
                let off = (r * bpr + b) * 26;
                slab[off] = 0x00;
                slab[off + 1] = 0x3C; // f16 = 1.0
                for j in 0..8 {
                    slab[off + 2 + j] = (((r * 19 + b * 7 + j * 31 + 3) & 0xFF)) as u8;
                    slab[off + 10 + j] = (((r * 37 + b * 11 + j * 71 + 11) & 0xFF)) as u8;
                    slab[off + 18 + j] = (((r * 53 + b * 17 + j * 113 + 5) & 0xFF)) as u8;
                }
            }
        }

        for drop_fine in [false, true] {
            let mut expected_i64 = 0i64;
            let mut expected_out = [0.0f32; 5];
            for r in 0..rows {
                let mut rsum = 0i32;
                for b in 0..bpr {
                    let off = (r * bpr + b) * 26;
                    for k in 0..32 {
                        let sh = (k % 4) * 2;
                        let d2 = (((slab[off + 2 + k / 4] >> sh) & 3) as i32) * 2 - 3;
                        let d1 = (((slab[off + 10 + k / 4] >> sh) & 3) as i32) * 2 - 3;
                        let d0 = (((slab[off + 18 + k / 4] >> sh) & 3) as i32) * 2 - 3;
                        let q = if drop_fine { 16 * d2 + 4 * d1 } else { 16 * d2 + 4 * d1 + d0 };
                        rsum += q * (x_q[b][k] as i32);
                    }
                }
                expected_out[r] = rsum as f32;
                expected_i64 += rsum as i64;
            }
            let mut out = [0.0f32; 5];
            let (lhs, ssum) = unsafe {
                matvec_p4_3_shard_avx2(&slab, bpr, 0, rows, &[1.0, 1.0], &x_q, out.as_mut_ptr(), f16_lut(), true, drop_fine)
            };
            assert_eq!(lhs, expected_i64);
            assert_eq!(ssum, (rows * bpr) as i64 * 0x3C00);
            for r in 0..rows {
                assert!((out[r] - expected_out[r]).abs() < 1e-4, "row {} mismatch", r);
            }
        }

        let mut out_f = [0.0f32; 5];
        unsafe { matvec_p4_3_f32_shard_avx2(&slab, bpr, 0, rows, &x_f32, out_f.as_mut_ptr(), f16_lut()) };
        for r in 0..rows {
            let mut ref_f = 0.0f32;
            for b in 0..bpr {
                let off = (r * bpr + b) * 26;
                for k in 0..32 {
                    let sh = (k % 4) * 2;
                    let d2 = (((slab[off + 2 + k / 4] >> sh) & 3) as i32) * 2 - 3;
                    let d1 = (((slab[off + 10 + k / 4] >> sh) & 3) as i32) * 2 - 3;
                    let d0 = (((slab[off + 18 + k / 4] >> sh) & 3) as i32) * 2 - 3;
                    ref_f += ((16 * d2 + 4 * d1 + d0) as f32) * x_f32[b * 32 + k];
                }
            }
            assert!((out_f[r] - ref_f).abs() < 1e-3, "p4_3 f32 row {} mismatch: {} vs {}", r, out_f[r], ref_f);
        }
    }

    #[test]
    fn simd_dot_i8_f32_head_matches_scalar() {
        let mut kq = [0i8; 256];
        let mut qh = [0.0f32; 256];
        for i in 0..256 {
            kq[i] = (((i as i32 * 41) % 255) - 127) as i8;
            qh[i] = ((i as f32) - 120.0) * 0.03125;
        }
        let sc = [0.15f32, 0.22, 0.08, 0.31, 0.19, 0.42, 0.11, 0.27];
        let a = dot_i8_f32_head(&kq, &sc, &qh, false);
        let b = dot_i8_f32_head(&kq, &sc, &qh, true);
        assert!((a - b).abs() < 1e-4, "i8_f32 mismatch scalar={} avx2={}", a, b);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_matmat_q8_tile_matches_gemmrg() {
        let rows = 9usize;
        let bpr = 20usize; // crosses 16-block flush boundary!
        let cols = bpr * 32;
        let t_count = 7usize; // 4 + 3
        let mut slab = vec![0u8; rows * bpr * 34];
        for r in 0..rows {
            for b in 0..bpr {
                let off = (r * bpr + b) * 34;
                let db = crate::f16::f32_to_f16(((r + b) as f32) * 0.02 + 0.05).to_le_bytes();
                slab[off] = db[0];
                slab[off + 1] = db[1];
                for k in 0..32 {
                    slab[off + 2 + k] = ((((r * 17 + b * 31 + k * 7) % 251) as i32 - 125) as i8) as u8;
                }
            }
        }
        let mut xd_all = Vec::new();
        let mut xq_all = Vec::new();
        let mut tmp_d = Vec::new();
        let mut tmp_q = Vec::new();
        for t in 0..t_count {
            let x: Vec<f32> = (0..cols).map(|c| (((t * 19 + c * 11) % 97) as f32 - 48.0) * 0.03).collect();
            quantize_act_q8(&x, &mut tmp_d, &mut tmp_q);
            xd_all.extend_from_slice(&tmp_d);
            xq_all.extend_from_slice(&tmp_q);
        }
        let mut out_tile = vec![0.0f32; t_count * rows];
        let mut out_ref = vec![0.0f32; t_count * rows];
        unsafe {
            matmat_q8_w8a8_tile_avx2(&slab, bpr, 0, rows, t_count, &xd_all, &xq_all, out_tile.as_mut_ptr(), rows, f16_lut());
            for t in 0..t_count {
                matvec_q8_w8a8_gemmrg_avx2(
                    &slab,
                    bpr,
                    0,
                    rows,
                    &xd_all[t * bpr..(t + 1) * bpr],
                    &xq_all[t * bpr..(t + 1) * bpr],
                    out_ref.as_mut_ptr().add(t * rows),
                    f16_lut(),
                );
            }
        }
        for i in 0..out_tile.len() {
            let diff = (out_tile[i] - out_ref[i]).abs();
            assert!(diff <= 1e-4, "tile mismatch at {i}: {} vs {} (diff={diff})", out_tile[i], out_ref[i]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_q5_0_q4_k_q6_k_avx2_match_scalar() {
        let rows = 5usize;
        let sbpr = 2usize; // 512 cols (16 blocks of 32)
        let cols = sbpr * 256;
        let bpr32 = cols / 32;
        let x: Vec<f32> = (0..cols).map(|c| (((c * 29) % 113) as f32 - 56.0) * 0.04).collect();
        let mut x_d = Vec::new();
        let mut x_q = Vec::new();
        let mut x_sum32 = Vec::new();
        let mut x_sum16 = Vec::new();
        quantize_act_q8_with_sums(&x, &mut x_d, &mut x_q, &mut x_sum32, &mut x_sum16);

        // Q5_0
        let mut q5_slab = vec![0u8; rows * bpr32 * 22];
        for r in 0..rows {
            for b in 0..bpr32 {
                let off = (r * bpr32 + b) * 22;
                let db = crate::f16::f32_to_f16(0.12 + (r as f32) * 0.03).to_le_bytes();
                q5_slab[off] = db[0];
                q5_slab[off + 1] = db[1];
                let qh = ((r as u32 * 0x9E37_79B9) ^ (b as u32 * 0x85EB_CA6B)).to_le_bytes();
                q5_slab[off + 2..off + 6].copy_from_slice(&qh);
                for j in 0..16 {
                    q5_slab[off + 6 + j] = ((r * 31 + b * 17 + j * 13) & 0xFF) as u8;
                }
            }
        }
        let mut out_q5 = vec![0.0f32; rows];
        unsafe { matvec_q5_0_w8a8_avx2(&q5_slab, bpr32, 0, rows, &x_d, &x_q, &x_sum32, out_q5.as_mut_ptr(), f16_lut()) };
        for r in 0..rows {
            let mut ref_v = 0.0f32;
            for b in 0..bpr32 {
                let off = (r * bpr32 + b) * 22;
                ref_v += dot_q5_0_q8_block32(&q5_slab[off..off + 22], &x_q[b], x_d[b], x_sum32[b]);
            }
            assert!((out_q5[r] - ref_v).abs() <= 1e-3, "q5_0 row {r}: {} vs {ref_v}", out_q5[r]);
        }

        // Q4_K
        let mut q4k_slab = vec![0u8; rows * sbpr * 144];
        for r in 0..rows {
            for b in 0..sbpr {
                let off = (r * sbpr + b) * 144;
                let db = crate::f16::f32_to_f16(0.08 + (r as f32) * 0.02).to_le_bytes();
                let dmb = crate::f16::f32_to_f16(0.03 + (b as f32) * 0.01).to_le_bytes();
                q4k_slab[off..off + 2].copy_from_slice(&db);
                q4k_slab[off + 2..off + 4].copy_from_slice(&dmb);
                for j in 0..12 {
                    q4k_slab[off + 4 + j] = ((r * 23 + b * 41 + j * 19) & 0xFF) as u8;
                }
                for j in 0..128 {
                    q4k_slab[off + 16 + j] = ((r * 59 + b * 13 + j * 7) & 0xFF) as u8;
                }
            }
        }
        let mut out_q4k = vec![0.0f32; rows];
        unsafe { matvec_q4_k_w8a8_avx2(&q4k_slab, sbpr, 0, rows, &x_d, &x_q, &x_sum32, out_q4k.as_mut_ptr(), f16_lut()) };
        for r in 0..rows {
            let mut ref_v = 0.0f32;
            for b in 0..sbpr {
                let off = (r * sbpr + b) * 144;
                ref_v += dot_q4_k_q8_block256(&q4k_slab[off..off + 144], &x_q[b * 8..b * 8 + 8], &x_d[b * 8..b * 8 + 8], &x_sum32[b * 8..b * 8 + 8]);
            }
            assert!((out_q4k[r] - ref_v).abs() <= 1e-3, "q4_k row {r}: {} vs {ref_v}", out_q4k[r]);
        }

        // Q6_K
        let mut q6k_slab = vec![0u8; rows * sbpr * 210];
        for r in 0..rows {
            for b in 0..sbpr {
                let off = (r * sbpr + b) * 210;
                for j in 0..128 {
                    q6k_slab[off + j] = ((r * 37 + b * 29 + j * 11) & 0xFF) as u8;
                }
                for j in 0..64 {
                    q6k_slab[off + 128 + j] = ((r * 71 + b * 19 + j * 5) & 0xFF) as u8;
                }
                for j in 0..16 {
                    q6k_slab[off + 192 + j] = ((((r * 13 + b * 7 + j * 9) % 41) as i32 - 20) as i8) as u8;
                }
                let db = crate::f16::f32_to_f16(0.05 + (r as f32) * 0.015).to_le_bytes();
                q6k_slab[off + 208..off + 210].copy_from_slice(&db);
            }
        }
        let mut out_q6k = vec![0.0f32; rows];
        unsafe { matvec_q6_k_w8a8_avx2(&q6k_slab, sbpr, 0, rows, &x_d, &x_q, &x_sum16, out_q6k.as_mut_ptr(), f16_lut()) };
        for r in 0..rows {
            let mut ref_v = 0.0f32;
            for b in 0..sbpr {
                let off = (r * sbpr + b) * 210;
                ref_v += dot_q6_k_q8_block256(&q6k_slab[off..off + 210], &x_q[b * 8..b * 8 + 8], &x_d[b * 8..b * 8 + 8], &x_sum16[b * 16..b * 16 + 16]);
            }
            assert!((out_q6k[r] - ref_v).abs() <= 1e-3, "q6_k row {r}: {} vs {ref_v}", out_q6k[r]);
        }
    }
}
