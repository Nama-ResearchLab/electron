//! electron Qwen2 / Qwen2.5 engine (`Q8_0` AVX2+FMA single-hsum kernels,
//! persistent `ThreadPool`, `Q8`/`Fp32` KV cache, GPT-2 BPE tokenizer).
//!
//! Enables band-for-band comparison on identical `Qwen2.5` GGUFs (`0.5B`,
//! `1.5B`) alongside `Gemma-3` and `BitNet b1.58`.

use crate::bitnet::BitNetTokenizer;
use crate::gemma3::{
    apply_rope_table, dequant_row, log_softmax_nll, matmat_quant_multi_batched, matvec_q8_multi_raw,
    matvec_quant, rmsnorm, BatchActBufs, QuantMatrix,
};
use crate::gguf::Gguf;
use crate::kv::{KvCache, KvCacheMode};
use crate::pool::ThreadPool;
use std::io;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Qwen2Config {
    pub n_layers: usize,
    pub n_ctx: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub rope_base: f32,
    pub norm_eps: f32,
}

pub struct Qwen2Layer {
    pub attn_norm: Vec<f32>,
    pub w_q: QuantMatrix,
    pub b_q: Option<Vec<f32>>,
    pub w_k: QuantMatrix,
    pub b_k: Option<Vec<f32>>,
    pub w_v: QuantMatrix,
    pub b_v: Option<Vec<f32>>,
    pub w_o: QuantMatrix,
    pub ffn_norm: Vec<f32>,
    pub w_gate: QuantMatrix,
    pub w_up: QuantMatrix,
    pub w_down: QuantMatrix,
}

pub struct Qwen2Model {
    pub cfg: Qwen2Config,
    pub g: Gguf,
    pub token_embd: QuantMatrix,
    pub lm_head: Option<QuantMatrix>,
    pub output_norm: Vec<f32>,
    pub layers: Vec<Qwen2Layer>,
    pub tokenizer: BitNetTokenizer,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
}

pub struct Qwen2Scratch {
    pub x: Vec<f32>,
    pub x_norm: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub ctx: Vec<f32>,
    pub proj: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub ffn_proj: Vec<f32>,
    pub x_final: Vec<f32>,
    pub logits: Vec<f32>,
    pub x_d: Vec<f32>,
    pub x_q: Vec<[i8; 32]>,
    pub scores: Vec<f32>,
}

impl Qwen2Scratch {
    pub fn new(cfg: &Qwen2Config, max_seq: usize) -> Self {
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_kv_head * cfg.head_dim;
        let max_blk = cfg.n_embd.max(q_dim).max(cfg.n_ff) / 32;
        Self {
            x: vec![0.0; cfg.n_embd],
            x_norm: vec![0.0; cfg.n_embd],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            ctx: vec![0.0; q_dim],
            proj: vec![0.0; cfg.n_embd],
            gate: vec![0.0; cfg.n_ff],
            up: vec![0.0; cfg.n_ff],
            ffn_proj: vec![0.0; cfg.n_embd],
            x_final: vec![0.0; cfg.n_embd],
            logits: vec![0.0; cfg.n_vocab],
            x_d: Vec::with_capacity(max_blk),
            x_q: Vec::with_capacity(max_blk),
            scores: vec![0.0; max_seq],
        }
    }
}

fn load_f32_vec(g: &Gguf, name: &str) -> io::Result<Vec<f32>> {
    let (_info, bytes) = g.tensor_bytes(name)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn load_opt_f32_vec(g: &Gguf, name: &str) -> io::Result<Option<Vec<f32>>> {
    if g.tensors.contains_key(name) {
        Ok(Some(load_f32_vec(g, name)?))
    } else {
        Ok(None)
    }
}

impl Qwen2Model {
    pub fn load(path: &Path) -> io::Result<Self> {
        let g = Gguf::open(path)?;
        let arch = g
            .metadata
            .get_str("general.architecture")
            .unwrap_or("qwen2")
            .to_string();
        if arch != "qwen2" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Qwen2Model expected general.architecture='qwen2', got '{arch}'"),
            ));
        }
        let u = |key: &str| -> io::Result<usize> {
            g.metadata
                .get_u32(&format!("qwen2.{key}"))
                .map(|v| v as usize)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("missing qwen2.{key}")))
        };
        let n_embd = u("embedding_length")?;
        let n_head = u("attention.head_count")?;
        let head_dim = n_embd / n_head;
        let tokenizer = BitNetTokenizer::load(&g)?;
        let n_vocab = g
            .metadata
            .get_u32("qwen2.vocab_size")
            .map(|v| v as usize)
            .unwrap_or_else(|| g.metadata.get_array_str("tokenizer.ggml.tokens").map(|t| t.len()).unwrap_or(0));
        let n_ctx = u("context_length")?.min(4096);
        let cfg = Qwen2Config {
            n_layers: u("block_count")?,
            n_ctx,
            n_embd,
            n_ff: u("feed_forward_length")?,
            n_head,
            n_kv_head: u("attention.head_count_kv")?,
            head_dim,
            n_vocab,
            rope_base: g.metadata.get_f32("qwen2.rope.freq_base").unwrap_or(1_000_000.0),
            norm_eps: g
                .metadata
                .get_f32("qwen2.attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-6),
        };

        let token_embd = QuantMatrix::from_gguf(&g, "token_embd.weight", false)?;
        let lm_head = if g.tensors.contains_key("output.weight") {
            Some(QuantMatrix::from_gguf(&g, "output.weight", false)?)
        } else {
            None
        };
        let output_norm = load_f32_vec(&g, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            layers.push(Qwen2Layer {
                attn_norm: load_f32_vec(&g, &format!("blk.{l}.attn_norm.weight"))?,
                w_q: QuantMatrix::from_gguf(&g, &format!("blk.{l}.attn_q.weight"), false)?,
                b_q: load_opt_f32_vec(&g, &format!("blk.{l}.attn_q.bias"))?,
                w_k: QuantMatrix::from_gguf(&g, &format!("blk.{l}.attn_k.weight"), false)?,
                b_k: load_opt_f32_vec(&g, &format!("blk.{l}.attn_k.bias"))?,
                w_v: QuantMatrix::from_gguf(&g, &format!("blk.{l}.attn_v.weight"), false)?,
                b_v: load_opt_f32_vec(&g, &format!("blk.{l}.attn_v.bias"))?,
                w_o: QuantMatrix::from_gguf(&g, &format!("blk.{l}.attn_output.weight"), false)?,
                ffn_norm: load_f32_vec(&g, &format!("blk.{l}.ffn_norm.weight"))?,
                w_gate: QuantMatrix::from_gguf(&g, &format!("blk.{l}.ffn_gate.weight"), false)?,
                w_up: QuantMatrix::from_gguf(&g, &format!("blk.{l}.ffn_up.weight"), false)?,
                w_down: QuantMatrix::from_gguf(&g, &format!("blk.{l}.ffn_down.weight"), false)?,
            });
        }

        let half = cfg.head_dim / 2;
        let mut rope_cos = vec![0.0f32; cfg.n_ctx * half];
        let mut rope_sin = vec![0.0f32; cfg.n_ctx * half];
        for pos in 0..cfg.n_ctx {
            for i in 0..half {
                let freq = 1.0f32 / cfg.rope_base.powf((2 * i) as f32 / cfg.head_dim as f32);
                let (s, c) = ((pos as f32) * freq).sin_cos();
                rope_cos[pos * half + i] = c;
                rope_sin[pos * half + i] = s;
            }
        }

        Ok(Self {
            cfg,
            g,
            token_embd,
            lm_head,
            output_norm,
            layers,
            tokenizer,
            rope_cos,
            rope_sin,
        })
    }

    pub fn new_kv(&self, max_ctx: usize, mode: KvCacheMode) -> KvCache {
        KvCache::new(self.cfg.n_layers, self.cfg.n_kv_head * self.cfg.head_dim, max_ctx, mode)
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn forward_token_qwen2(
    model: &Qwen2Model,
    kv: &mut KvCache,
    sb: &mut Qwen2Scratch,
    pool: &ThreadPool,
    avx2_fma: bool,
    token_id: usize,
    pos: usize,
    compute_logits: bool,
) {
    let cfg = &model.cfg;
    let raw = model.g.raw_slice();
    dequant_row(&model.token_embd, raw, token_id, &mut sb.x);

    let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
    let n_kv_groups = cfg.n_head / cfg.n_kv_head;

    for (l, layer) in model.layers.iter().enumerate() {
        rmsnorm(&sb.x, &layer.attn_norm, cfg.norm_eps, &mut sb.x_norm);
        matvec_q8_multi_raw(
            &[
                (&layer.w_q, sb.q.as_mut_ptr()),
                (&layer.w_k, sb.k.as_mut_ptr()),
                (&layer.w_v, sb.v.as_mut_ptr()),
            ],
            raw,
            &sb.x_norm,
            &mut sb.x_d,
            &mut sb.x_q,
            pool,
            avx2_fma,
        );
        if let Some(bq) = &layer.b_q {
            for (y, &b) in sb.q.iter_mut().zip(bq.iter()) {
                *y += b;
            }
        }
        if let Some(bk) = &layer.b_k {
            for (y, &b) in sb.k.iter_mut().zip(bk.iter()) {
                *y += b;
            }
        }
        if let Some(bv) = &layer.b_v {
            for (y, &b) in sb.v.iter_mut().zip(bv.iter()) {
                *y += b;
            }
        }

        apply_rope_table(&mut sb.q, cfg.head_dim, pos, &model.rope_cos, &model.rope_sin);
        apply_rope_table(&mut sb.k, cfg.head_dim, pos, &model.rope_cos, &model.rope_sin);
        kv.store(l, pos, &sb.k, &sb.v);

        let n_past = pos + 1;
        let scores = &mut sb.scores[..n_past];
        for h in 0..cfg.n_head {
            let kv_h = h / n_kv_groups;
            let kv_head_off = kv_h * cfg.head_dim;
            let qh = &sb.q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for p in 0..=pos {
                let sc = kv.dot_k(l, p, kv_head_off, cfg.head_dim, qh, avx2_fma) * attn_scale;
                scores[p] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut sum_e = 0.0f32;
            for sc in scores.iter_mut() {
                *sc = (*sc - max_s).exp();
                sum_e += *sc;
            }
            let inv_sum = 1.0 / sum_e;
            let out_h = &mut sb.ctx[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            out_h.fill(0.0);
            for p in 0..=pos {
                kv.accum_v(l, p, kv_head_off, cfg.head_dim, scores[p] * inv_sum, out_h);
            }
        }

        matvec_quant(&layer.w_o, raw, &sb.ctx, &mut sb.x_d, &mut sb.x_q, &mut sb.proj, pool, avx2_fma, false);
        for i in 0..cfg.n_embd {
            sb.x[i] += sb.proj[i];
        }

        rmsnorm(&sb.x, &layer.ffn_norm, cfg.norm_eps, &mut sb.x_norm);
        matvec_q8_multi_raw(
            &[(&layer.w_gate, sb.gate.as_mut_ptr()), (&layer.w_up, sb.up.as_mut_ptr())],
            raw,
            &sb.x_norm,
            &mut sb.x_d,
            &mut sb.x_q,
            pool,
            avx2_fma,
        );
        for i in 0..cfg.n_ff {
            sb.gate[i] = silu(sb.gate[i]) * sb.up[i];
        }
        matvec_quant(&layer.w_down, raw, &sb.gate, &mut sb.x_d, &mut sb.x_q, &mut sb.ffn_proj, pool, avx2_fma, false);
        for i in 0..cfg.n_embd {
            sb.x[i] += sb.ffn_proj[i];
        }
    }

    if compute_logits {
        rmsnorm(&sb.x, &model.output_norm, cfg.norm_eps, &mut sb.x_final);
        let head = model.lm_head.as_ref().unwrap_or(&model.token_embd);
        matvec_quant(head, raw, &sb.x_final, &mut sb.x_d, &mut sb.x_q, &mut sb.logits, pool, avx2_fma, true);
    }
}

/// CHUNK-batched prefill for Qwen2 / Qwen2.5: streams each weight matrix once
/// per chunk (`<= 256` tokens) using `matmat_q8_w8a8_tile_avx2` (`2 rows x 4 tokens`)
/// and fused QKV / gate+up dispatches. Matches `forward_token_qwen2` numerics.
pub fn forward_prompt_qwen2_batched(
    model: &Qwen2Model,
    kv: &mut KvCache,
    sb: &mut Qwen2Scratch,
    pool: &ThreadPool,
    avx2_fma: bool,
    token_ids: &[usize],
    start_pos: usize,
    compute_logits_last: bool,
) {
    const CHUNK: usize = 256;
    if token_ids.is_empty() {
        return;
    }
    let cfg = &model.cfg;
    let raw = model.g.raw_slice();
    let d = cfg.n_embd;
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_kv_head * cfg.head_dim;
    let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
    let n_kv_groups = cfg.n_head / cfg.n_kv_head;
    let alloc_t = token_ids.len().min(CHUNK);

    let mut x = vec![0.0f32; alloc_t * d];
    let mut xn = vec![0.0f32; alloc_t * d];
    let mut qm = vec![0.0f32; alloc_t * q_dim];
    let mut km = vec![0.0f32; alloc_t * kv_dim];
    let mut vm = vec![0.0f32; alloc_t * kv_dim];
    let mut ctx = vec![0.0f32; alloc_t * q_dim];
    let mut aproj = vec![0.0f32; alloc_t * d];
    let mut gate = vec![0.0f32; alloc_t * cfg.n_ff];
    let mut up = vec![0.0f32; alloc_t * cfg.n_ff];
    let mut fproj = vec![0.0f32; alloc_t * d];
    let mut act_bufs = BatchActBufs::default();

    let mut chunk_start = 0usize;
    while chunk_start < token_ids.len() {
        let t_count = (token_ids.len() - chunk_start).min(CHUNK);
        for t in 0..t_count {
            dequant_row(&model.token_embd, raw, token_ids[chunk_start + t], &mut x[t * d..(t + 1) * d]);
        }
        for (l, layer) in model.layers.iter().enumerate() {
            for t in 0..t_count {
                rmsnorm(&x[t * d..(t + 1) * d], &layer.attn_norm, cfg.norm_eps, &mut xn[t * d..(t + 1) * d]);
            }
            matmat_quant_multi_batched(
                &[
                    (&layer.w_q, &mut qm[..t_count * q_dim]),
                    (&layer.w_k, &mut km[..t_count * kv_dim]),
                    (&layer.w_v, &mut vm[..t_count * kv_dim]),
                ],
                raw,
                &xn[..t_count * d],
                d,
                t_count,
                pool,
                avx2_fma,
                &mut act_bufs,
            );
            for t in 0..t_count {
                if let Some(bq) = &layer.b_q {
                    let qs = &mut qm[t * q_dim..(t + 1) * q_dim];
                    for (y, &b) in qs.iter_mut().zip(bq.iter()) {
                        *y += b;
                    }
                }
                if let Some(bk) = &layer.b_k {
                    let ks = &mut km[t * kv_dim..(t + 1) * kv_dim];
                    for (y, &b) in ks.iter_mut().zip(bk.iter()) {
                        *y += b;
                    }
                }
                if let Some(bv) = &layer.b_v {
                    let vs = &mut vm[t * kv_dim..(t + 1) * kv_dim];
                    for (y, &b) in vs.iter_mut().zip(bv.iter()) {
                        *y += b;
                    }
                }
                let pos = start_pos + chunk_start + t;
                apply_rope_table(&mut qm[t * q_dim..(t + 1) * q_dim], cfg.head_dim, pos, &model.rope_cos, &model.rope_sin);
                apply_rope_table(&mut km[t * kv_dim..(t + 1) * kv_dim], cfg.head_dim, pos, &model.rope_cos, &model.rope_sin);
                kv.store(l, pos, &km[t * kv_dim..(t + 1) * kv_dim], &vm[t * kv_dim..(t + 1) * kv_dim]);

                let n_past = pos + 1;
                let scores = &mut sb.scores[..n_past];
                for h in 0..cfg.n_head {
                    let kv_h = h / n_kv_groups;
                    let kv_head_off = kv_h * cfg.head_dim;
                    let qh = &qm[t * q_dim + h * cfg.head_dim..t * q_dim + (h + 1) * cfg.head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for p in 0..=pos {
                        let sc = kv.dot_k(l, p, kv_head_off, cfg.head_dim, qh, avx2_fma) * attn_scale;
                        scores[p] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for sc in scores.iter_mut() {
                        *sc = (*sc - max_s).exp();
                        sum_e += *sc;
                    }
                    let inv_sum = 1.0 / sum_e;
                    let out_h = &mut ctx[t * q_dim + h * cfg.head_dim..t * q_dim + (h + 1) * cfg.head_dim];
                    out_h.fill(0.0);
                    for p in 0..=pos {
                        kv.accum_v(l, p, kv_head_off, cfg.head_dim, scores[p] * inv_sum, out_h);
                    }
                }
            }

            matmat_quant_multi_batched(
                &[(&layer.w_o, &mut aproj[..t_count * d])],
                raw,
                &ctx[..t_count * q_dim],
                q_dim,
                t_count,
                pool,
                avx2_fma,
                &mut act_bufs,
            );
            for i in 0..t_count * d {
                x[i] += aproj[i];
            }

            for t in 0..t_count {
                rmsnorm(&x[t * d..(t + 1) * d], &layer.ffn_norm, cfg.norm_eps, &mut xn[t * d..(t + 1) * d]);
            }
            matmat_quant_multi_batched(
                &[
                    (&layer.w_gate, &mut gate[..t_count * cfg.n_ff]),
                    (&layer.w_up, &mut up[..t_count * cfg.n_ff]),
                ],
                raw,
                &xn[..t_count * d],
                d,
                t_count,
                pool,
                avx2_fma,
                &mut act_bufs,
            );
            for idx in 0..t_count * cfg.n_ff {
                gate[idx] = silu(gate[idx]) * up[idx];
            }
            matmat_quant_multi_batched(
                &[(&layer.w_down, &mut fproj[..t_count * d])],
                raw,
                &gate[..t_count * cfg.n_ff],
                cfg.n_ff,
                t_count,
                pool,
                avx2_fma,
                &mut act_bufs,
            );
            for i in 0..t_count * d {
                x[i] += fproj[i];
            }
        }
        chunk_start += t_count;
    }

    if compute_logits_last {
        let last_t = (token_ids.len() - 1) % CHUNK;
        rmsnorm(&x[last_t * d..(last_t + 1) * d], &model.output_norm, cfg.norm_eps, &mut sb.x_final);
        let head = model.lm_head.as_ref().unwrap_or(&model.token_embd);
        matvec_quant(head, raw, &sb.x_final, &mut sb.x_d, &mut sb.x_q, &mut sb.logits, pool, avx2_fma, true);
    }
}

/// Evaluate exact sliding-window cross-entropy NLL over `window_tokens` for positions
/// `>= score_from` (`p -> window_tokens[p + 1]`) using batched prefill + 4-token tiled head.
pub fn eval_window_nll_qwen2(
    model: &Qwen2Model,
    kv: &mut KvCache,
    sb: &mut Qwen2Scratch,
    pool: &ThreadPool,
    avx2_fma: bool,
    window_tokens: &[usize],
    score_from: usize,
) -> (f64, usize) {
    if window_tokens.len() < 2 || score_from + 1 >= window_tokens.len() {
        return (0.0, 0);
    }
    const CHUNK: usize = 256;
    let cfg = &model.cfg;
    let raw = model.g.raw_slice();
    let d = cfg.n_embd;
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_kv_head * cfg.head_dim;
    let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
    let n_kv_groups = cfg.n_head / cfg.n_kv_head;
    let n_eval_total = window_tokens.len() - 1;
    let alloc_t = n_eval_total.min(CHUNK);

    let mut x = vec![0.0f32; alloc_t * d];
    let mut xn = vec![0.0f32; alloc_t * d];
    let mut qm = vec![0.0f32; alloc_t * q_dim];
    let mut km = vec![0.0f32; alloc_t * kv_dim];
    let mut vm = vec![0.0f32; alloc_t * kv_dim];
    let mut ctx = vec![0.0f32; alloc_t * q_dim];
    let mut aproj = vec![0.0f32; alloc_t * d];
    let mut gate = vec![0.0f32; alloc_t * cfg.n_ff];
    let mut up = vec![0.0f32; alloc_t * cfg.n_ff];
    let mut fproj = vec![0.0f32; alloc_t * d];
    let mut act_bufs = BatchActBufs::default();
    let head = model.lm_head.as_ref().unwrap_or(&model.token_embd);
    let mut head_xn = vec![0.0f32; 4 * d];
    let mut head_logits = vec![0.0f32; 4 * cfg.n_vocab];
    let mut head_targets = [0usize; 4];

    let mut total_nll = 0.0f64;
    let mut scored = 0usize;
    let mut chunk_start = 0usize;
    while chunk_start < n_eval_total {
        let t_count = (n_eval_total - chunk_start).min(CHUNK);
        for t in 0..t_count {
            dequant_row(&model.token_embd, raw, window_tokens[chunk_start + t], &mut x[t * d..(t + 1) * d]);
        }
        for (l, layer) in model.layers.iter().enumerate() {
            for t in 0..t_count {
                rmsnorm(&x[t * d..(t + 1) * d], &layer.attn_norm, cfg.norm_eps, &mut xn[t * d..(t + 1) * d]);
            }
            matmat_quant_multi_batched(
                &[
                    (&layer.w_q, &mut qm[..t_count * q_dim]),
                    (&layer.w_k, &mut km[..t_count * kv_dim]),
                    (&layer.w_v, &mut vm[..t_count * kv_dim]),
                ],
                raw,
                &xn[..t_count * d],
                d,
                t_count,
                pool,
                avx2_fma,
                &mut act_bufs,
            );
            for t in 0..t_count {
                if let Some(bq) = &layer.b_q {
                    for (y, &b) in qm[t * q_dim..(t + 1) * q_dim].iter_mut().zip(bq.iter()) { *y += b; }
                }
                if let Some(bk) = &layer.b_k {
                    for (y, &b) in km[t * kv_dim..(t + 1) * kv_dim].iter_mut().zip(bk.iter()) { *y += b; }
                }
                if let Some(bv) = &layer.b_v {
                    for (y, &b) in vm[t * kv_dim..(t + 1) * kv_dim].iter_mut().zip(bv.iter()) { *y += b; }
                }
                let pos = chunk_start + t;
                apply_rope_table(&mut qm[t * q_dim..(t + 1) * q_dim], cfg.head_dim, pos, &model.rope_cos, &model.rope_sin);
                apply_rope_table(&mut km[t * kv_dim..(t + 1) * kv_dim], cfg.head_dim, pos, &model.rope_cos, &model.rope_sin);
                kv.store(l, pos, &km[t * kv_dim..(t + 1) * kv_dim], &vm[t * kv_dim..(t + 1) * kv_dim]);
                let n_past = pos + 1;
                let scores = &mut sb.scores[..n_past];
                for h in 0..cfg.n_head {
                    let kv_h = h / n_kv_groups;
                    let kv_head_off = kv_h * cfg.head_dim;
                    let qh = &qm[t * q_dim + h * cfg.head_dim..t * q_dim + (h + 1) * cfg.head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for p in 0..=pos {
                        let sc = kv.dot_k(l, p, kv_head_off, cfg.head_dim, qh, avx2_fma) * attn_scale;
                        scores[p] = sc;
                        if sc > max_s { max_s = sc; }
                    }
                    let mut sum_e = 0.0f32;
                    for sc in scores.iter_mut() {
                        *sc = (*sc - max_s).exp();
                        sum_e += *sc;
                    }
                    let inv_sum = 1.0 / sum_e;
                    let out_h = &mut ctx[t * q_dim + h * cfg.head_dim..t * q_dim + (h + 1) * cfg.head_dim];
                    out_h.fill(0.0);
                    for p in 0..=pos {
                        kv.accum_v(l, p, kv_head_off, cfg.head_dim, scores[p] * inv_sum, out_h);
                    }
                }
            }
            matmat_quant_multi_batched(
                &[(&layer.w_o, &mut aproj[..t_count * d])],
                raw,
                &ctx[..t_count * q_dim],
                q_dim,
                t_count,
                pool,
                avx2_fma,
                &mut act_bufs,
            );
            for i in 0..t_count * d { x[i] += aproj[i]; }
            for t in 0..t_count {
                rmsnorm(&x[t * d..(t + 1) * d], &layer.ffn_norm, cfg.norm_eps, &mut xn[t * d..(t + 1) * d]);
            }
            matmat_quant_multi_batched(
                &[(&layer.w_gate, &mut gate[..t_count * cfg.n_ff]), (&layer.w_up, &mut up[..t_count * cfg.n_ff])],
                raw,
                &xn[..t_count * d],
                d,
                t_count,
                pool,
                avx2_fma,
                &mut act_bufs,
            );
            for idx in 0..t_count * cfg.n_ff { gate[idx] = silu(gate[idx]) * up[idx]; }
            matmat_quant_multi_batched(
                &[(&layer.w_down, &mut fproj[..t_count * d])],
                raw,
                &gate[..t_count * cfg.n_ff],
                cfg.n_ff,
                t_count,
                pool,
                avx2_fma,
                &mut act_bufs,
            );
            for i in 0..t_count * d { x[i] += fproj[i]; }
        }
        let mut t = 0usize;
        while t < t_count {
            if chunk_start + t < score_from {
                t += 1;
                continue;
            }
            let mut batch_n = 0usize;
            while batch_n < 4 && t + batch_n < t_count {
                let pos = chunk_start + t + batch_n;
                rmsnorm(&x[(t + batch_n) * d..(t + batch_n + 1) * d], &model.output_norm, cfg.norm_eps, &mut head_xn[batch_n * d..(batch_n + 1) * d]);
                head_targets[batch_n] = window_tokens[pos + 1];
                batch_n += 1;
            }
            if batch_n > 0 {
                matmat_quant_multi_batched(
                    &[(head, &mut head_logits[..batch_n * cfg.n_vocab])],
                    raw,
                    &head_xn[..batch_n * d],
                    d,
                    batch_n,
                    pool,
                    avx2_fma,
                    &mut act_bufs,
                );
                for j in 0..batch_n {
                    total_nll += log_softmax_nll(&head_logits[j * cfg.n_vocab..(j + 1) * cfg.n_vocab], head_targets[j]);
                    scored += 1;
                }
            }
            t += batch_n;
        }
        chunk_start += t_count;
    }
    (total_nll, scored)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::has_avx2_fma;
    use std::path::PathBuf;

    fn resolve_qwen2_fixture() -> Option<PathBuf> {
        std::env::var("ELECTRON_QWEN2_GGUF").ok().map(PathBuf::from).filter(|p| p.exists())
    }

    #[test]
    fn qwen2_batched_prefill_matches_token_loop() {
        let Some(path) = resolve_qwen2_fixture() else {
            eprintln!("[SKIP] Qwen2 GGUF fixture absent; clean-room skip verified.");
            return;
        };
        let model = Qwen2Model::load(&path).unwrap();
        let pool = ThreadPool::new(4);
        let avx2 = has_avx2_fma();
        let prompt = "The quick brown fox jumps over the lazy dog near the river bank. ".repeat(3);
        let ids: Vec<usize> = model.tokenizer.encode(&prompt).into_iter().map(|t| t as usize).collect();
        assert!(ids.len() >= 16);

        let mut kv_tok = model.new_kv(ids.len() + 16, KvCacheMode::Q8);
        let mut sb_tok = Qwen2Scratch::new(&model.cfg, ids.len() + 16);
        for (pos, &tok) in ids.iter().enumerate() {
            forward_token_qwen2(&model, &mut kv_tok, &mut sb_tok, &pool, avx2, tok, pos, pos + 1 == ids.len());
        }

        let mut kv_bat = model.new_kv(ids.len() + 16, KvCacheMode::Q8);
        let mut sb_bat = Qwen2Scratch::new(&model.cfg, ids.len() + 16);
        forward_prompt_qwen2_batched(&model, &mut kv_bat, &mut sb_bat, &pool, avx2, &ids, 0, true);

        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in sb_tok.logits.iter().zip(sb_bat.logits.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        let top_tok = sb_tok.logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        let top_bat = sb_bat.logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        eprintln!("[qwen2-batch-test] ntok={} cos={:.8} top1 {}=={}", ids.len(), cos, top_tok, top_bat);
        assert_eq!(top_tok, top_bat);
        assert!(cos >= 0.9999, "qwen2 batched prefill cos={cos}");
    }
}
