//! KV-cache storage supporting FP32 and INT8 (`Q8` block-32) compression (`~3.76x` KV RAM savings).

use crate::simd::{dot_f32_slice, dot_i8_f32_head};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheMode {
    Fp32,
    Q8,
}

pub struct KvCache {
    pub mode: KvCacheMode,
    pub max_ctx: usize,
    pub kv_dim: usize,
    pub n_layers: usize,
    pub k_f32: Vec<Vec<f32>>,
    pub v_f32: Vec<Vec<f32>>,
    pub k_q8: Vec<Vec<i8>>,
    pub k_sc: Vec<Vec<f32>>,
    pub v_q8: Vec<Vec<i8>>,
    pub v_sc: Vec<Vec<f32>>,
}

impl KvCache {
    pub fn new(n_layers: usize, kv_dim: usize, max_ctx: usize, mode: KvCacheMode) -> Self {
        let nb = kv_dim / 32;
        assert_eq!(kv_dim % 32, 0);
        match mode {
            KvCacheMode::Fp32 => Self {
                mode,
                max_ctx,
                kv_dim,
                n_layers,
                k_f32: vec![vec![0.0; max_ctx * kv_dim]; n_layers],
                v_f32: vec![vec![0.0; max_ctx * kv_dim]; n_layers],
                k_q8: Vec::new(),
                k_sc: Vec::new(),
                v_q8: Vec::new(),
                v_sc: Vec::new(),
            },
            KvCacheMode::Q8 => Self {
                mode,
                max_ctx,
                kv_dim,
                n_layers,
                k_f32: Vec::new(),
                v_f32: Vec::new(),
                k_q8: vec![vec![0i8; max_ctx * kv_dim]; n_layers],
                k_sc: vec![vec![0.0f32; max_ctx * nb]; n_layers],
                v_q8: vec![vec![0i8; max_ctx * kv_dim]; n_layers],
                v_sc: vec![vec![0.0f32; max_ctx * nb]; n_layers],
            },
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self.mode {
            KvCacheMode::Fp32 => (self.k_f32.len() + self.v_f32.len()) * self.max_ctx * self.kv_dim * 4,
            KvCacheMode::Q8 => {
                let nb = self.kv_dim / 32;
                (self.k_q8.len() + self.v_q8.len()) * self.max_ctx * (self.kv_dim + nb * 4)
            }
        }
    }

    pub fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        match self.mode {
            KvCacheMode::Fp32 => {
                let off = pos * self.kv_dim;
                self.k_f32[layer][off..off + self.kv_dim].copy_from_slice(k);
                self.v_f32[layer][off..off + self.kv_dim].copy_from_slice(v);
            }
            KvCacheMode::Q8 => {
                let nb = self.kv_dim / 32;
                let off = pos * self.kv_dim;
                let sc_off = pos * nb;
                quantize_slice_32(k, &mut self.k_q8[layer][off..off + self.kv_dim], &mut self.k_sc[layer][sc_off..sc_off + nb]);
                quantize_slice_32(v, &mut self.v_q8[layer][off..off + self.kv_dim], &mut self.v_sc[layer][sc_off..sc_off + nb]);
            }
        }
    }

    pub fn dot_k(&self, layer: usize, pos: usize, kv_head_off: usize, head_dim: usize, qh: &[f32], avx2: bool) -> f32 {
        match self.mode {
            KvCacheMode::Fp32 => {
                let s = pos * self.kv_dim + kv_head_off;
                dot_f32_slice(qh, &self.k_f32[layer][s..s + head_dim], avx2)
            }
            KvCacheMode::Q8 => {
                let nb_head = head_dim / 32;
                let s = pos * self.kv_dim + kv_head_off;
                let sc_s = pos * (self.kv_dim / 32) + (kv_head_off / 32);
                dot_i8_f32_head(
                    &self.k_q8[layer][s..s + head_dim],
                    &self.k_sc[layer][sc_s..sc_s + nb_head],
                    qh,
                    avx2,
                )
            }
        }
    }

    pub fn accum_v(&self, layer: usize, pos: usize, kv_head_off: usize, head_dim: usize, prob: f32, out_h: &mut [f32]) {
        match self.mode {
            KvCacheMode::Fp32 => {
                let vh = &self.v_f32[layer][pos * self.kv_dim + kv_head_off..pos * self.kv_dim + kv_head_off + head_dim];
                for i in 0..head_dim {
                    out_h[i] += prob * vh[i];
                }
            }
            KvCacheMode::Q8 => {
                let nb_head = head_dim / 32;
                let s = pos * self.kv_dim + kv_head_off;
                let sc_s = pos * (self.kv_dim / 32) + (kv_head_off / 32);
                for b in 0..nb_head {
                    let scale = prob * self.v_sc[layer][sc_s + b];
                    let vq = &self.v_q8[layer][s + b * 32..s + b * 32 + 32];
                    let dst = &mut out_h[b * 32..b * 32 + 32];
                    for k in 0..32 {
                        dst[k] += scale * (vq[k] as f32);
                    }
                }
            }
        }
    }
}

#[inline]
fn quantize_slice_32(src: &[f32], dst_q: &mut [i8], dst_s: &mut [f32]) {
    let nb = src.len() / 32;
    for b in 0..nb {
        let xb = &src[b * 32..b * 32 + 32];
        let mut amax = 0.0f32;
        for &v in xb {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        dst_s[b] = d;
        for k in 0..32 {
            dst_q[b * 32 + k] = (xb[k] * id).round().clamp(-127.0, 127.0) as i8;
        }
    }
}
