//! Unified Gemma-3 270M pure-Rust engine (`electron`):
//! Supports BOTH Q8_0 `.gguf` and Block-32 Base-4 `.elp4` (`P4_3` 6.5 bpw & `P4_2` 4.5 bpw) with:
//! - Persistent `ThreadPool` + whole-shard AVX2+FMA loops + 256 KB L2 `f16` LUT
//! - Fused W8A8 / P4_3 integer ABFT (one MAC computes output AND i64 checksum)
//! - Runtime-selectable FP32 / INT8 (`Q8`) KV Cache + precomputed RoPE tables

use crate::elp4::Elp4File;
use crate::f16::f16_lut;
use crate::gguf::{GgmlType, Gguf};
use crate::kv::{KvCache, KvCacheMode};
use crate::pool::ThreadPool;
use crate::simd::{
    dot_i8_block32, dot_p4_2_q8_block32, dot_p4_3_q8_block32, dot_q4_0_q8_block32,
    dot_q4_k_q8_block256, dot_q5_0_q8_block32, dot_q6_k_q8_block256, dot_q8_f32_block32,
    get_scale_min_k4, quantize_act_q8, quantize_act_q8_with_sums, P4_DIGIT_LUT,
};
#[cfg(target_arch = "x86_64")]
use crate::simd::{
    gemm_q8_w8a8_shard_avx2, matmat_q8_w8a8_tile_avx2, matvec_p4_3_f32_shard_avx2,
    matvec_p4_3_shard_avx2, matvec_q4_0_head_fast_avx2, matvec_q4_k_w8a8_avx2,
    matvec_q5_0_w8a8_avx2, matvec_q6_k_w8a8_avx2, matvec_q8_f32_shard_avx2,
    matvec_q8_gemm_rep_avx2, matvec_q8_w8a8_gemm8_fast_avx2, matvec_q8_w8a8_gemmf64_avx2,
    matvec_q8_w8a8_gemmrg_avx2, matvec_q8_w8a8_head_fast_avx2, matvec_q8_w8a8_shard2_avx2,
    matvec_q8_w8a8_shard_avx2, matvec_q8_w8a8_shardpf_avx2, matvec_q8_w8a8_shardsa_avx2,
};
use std::collections::HashMap;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

#[derive(Debug, Clone)]
pub struct Gemma3Config {
    pub n_layers: usize,
    pub n_ctx: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rope_global_base: f32,
    pub rope_local_base: f32,
    pub norm_eps: f32,
    pub n_vocab: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    Q80,
    Q40,
    Q50,
    Q4K,
    Q6K,
    P42,
    P43,
}

pub struct QuantMatrix {
    pub fmt: WeightFormat,
    pub rows: usize,
    pub cols: usize,
    pub bytes_start: usize,
    pub bytes_len: usize,
    pub weight_col_sum_i64: Vec<i64>,
    pub scale_col_sum_i64: i64,
    /// Optional repacked 8-row tile copy of the Q8_0 blocks
    /// (electron, built at load when ELECTRON_REPACK_DECODE=1).
    pub rep: Option<std::sync::Arc<Vec<u8>>>,
}

impl QuantMatrix {
    pub fn from_gguf(g: &Gguf, name: &str, precompute_abft: bool) -> io::Result<Self> {
        let (info, slice) = g.tensor_bytes(name)?;
        let fmt = match info.ty {
            GgmlType::Q80 => WeightFormat::Q80,
            GgmlType::Q40 => WeightFormat::Q40,
            GgmlType::Q50 => WeightFormat::Q50,
            GgmlType::Q4K => WeightFormat::Q4K,
            GgmlType::Q6K => WeightFormat::Q6K,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported quant type for {}: {:?}", name, other),
                ));
            }
        };
        let cols = info.shape[0] as usize;
        let rows = info.shape[1] as usize;
        if matches!(fmt, WeightFormat::Q4K | WeightFormat::Q6K) {
            assert_eq!(cols % 256, 0, "Q4K/Q6K tensor {} cols={} not divisible by 256", name, cols);
        } else {
            assert_eq!(cols % 32, 0, "tensor {} cols={} not divisible by 32", name, cols);
        }
        let bpr = cols / 32;
        let expected_len = match fmt {
            WeightFormat::Q80 => rows * bpr * 34,
            WeightFormat::Q40 => rows * bpr * 18,
            WeightFormat::Q50 => rows * bpr * 22,
            WeightFormat::Q4K => rows * (cols / 256) * 144,
            WeightFormat::Q6K => rows * (cols / 256) * 210,
            WeightFormat::P42 | WeightFormat::P43 => unreachable!(),
        };
        assert_eq!(slice.len(), expected_len, "tensor {} byte len mismatch", name);
        let bytes_start = (g.data_start + info.offset) as usize;
        let bytes_len = slice.len();

        let (weight_col_sum_i64, scale_col_sum_i64) = if precompute_abft && fmt == WeightFormat::Q80 {
            let mut wsum = vec![0i64; cols];
            let mut ssum = 0i64;
            for r in 0..rows {
                let row_off = r * bpr * 34;
                for b in 0..bpr {
                    let bo = row_off + b * 34;
                    let d_bits = u16::from_le_bytes([slice[bo], slice[bo + 1]]);
                    ssum += d_bits as i64;
                    let base = b * 32;
                    for k in 0..32 {
                        wsum[base + k] += (slice[bo + 2 + k] as i8) as i64;
                    }
                }
            }
            (wsum, ssum)
        } else {
            (Vec::new(), 0)
        };

        Ok(Self {
            fmt,
            rows,
            cols,
            bytes_start,
            bytes_len,
            weight_col_sum_i64,
            scale_col_sum_i64,
            rep: if fmt == WeightFormat::Q80 && repack_decode_enabled() {
                Some(std::sync::Arc::new(crate::simd::repack_q8_tiles(slice, rows, cols)))
            } else {
                None
            },
        })
    }

    pub fn from_elp4(ed: &Elp4File, name: &str, load_abft: bool) -> io::Result<Self> {
        let meta = ed.tensor_meta(name)?;
        let fmt = match meta.dtype {
            1 => WeightFormat::P42,
            2 => WeightFormat::P43,
            3 => WeightFormat::Q80,
            d => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported ELP4 dtype {} for {}", d, name),
                ))
            }
        };
        let col_sums = if load_abft { ed.abft_col_sums(meta) } else { Vec::new() };
        Ok(Self {
            fmt,
            rows: meta.rows,
            cols: meta.cols,
            bytes_start: meta.data_off,
            bytes_len: meta.data_len,
            weight_col_sum_i64: col_sums,
            scale_col_sum_i64: meta.abft_scale_sum,
            rep: None,
        })
    }

    #[inline(always)]
    pub fn blk_bytes(&self) -> usize {
        match self.fmt {
            WeightFormat::Q80 => 34,
            WeightFormat::Q40 => 18,
            WeightFormat::Q50 => 22,
            WeightFormat::Q4K => 144,
            WeightFormat::Q6K => 210,
            WeightFormat::P42 => 18,
            WeightFormat::P43 => 26,
        }
    }

    #[inline(always)]
    pub fn raw<'a>(&self, file_bytes: &'a [u8]) -> &'a [u8] {
        &file_bytes[self.bytes_start..self.bytes_start + self.bytes_len]
    }
}

pub enum BackingStore {
    Gguf(Gguf),
    Elp4(Elp4File),
}

impl BackingStore {
    #[inline(always)]
    pub fn raw(&self) -> &[u8] {
        match self {
            BackingStore::Gguf(g) => g.raw_slice(),
            BackingStore::Elp4(e) => e.raw(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BlockGateLayerPlan {
    pub active_blocks: Vec<usize>,
    pub active_alphas: Vec<f32>,
    pub total_blocks: usize,
}

fn extract_2d_f32(section: &str, key: &str, n_layers: usize, n_blocks: usize) -> io::Result<Vec<Vec<f32>>> {
    let pat = format!("\"{}\"", key);
    let pos = section
        .find(&pat)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("missing key {}", key)))?;
    let rest = &section[pos + pat.len()..];
    let start = rest
        .find('[')
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("missing array {}", key)))?;
    let s = &rest[start..];
    let mut depth = 0i32;
    let mut rows = Vec::with_capacity(n_layers);
    let mut cur_row = Vec::with_capacity(n_blocks);
    let mut buf = String::new();
    for ch in s.chars() {
        match ch {
            '[' => {
                depth += 1;
                if depth == 2 {
                    cur_row.clear();
                }
            }
            ']' => {
                if !buf.is_empty() && depth == 2 {
                    let v: f32 = buf.trim().parse().map_err(|e| {
                        io::Error::new(io::ErrorKind::InvalidData, format!("bad f32 {:?}: {}", buf, e))
                    })?;
                    cur_row.push(v);
                    buf.clear();
                }
                if depth == 2 {
                    rows.push(cur_row.clone());
                } else if depth == 1 {
                    break;
                }
                depth -= 1;
            }
            ',' => {
                if !buf.is_empty() && depth == 2 {
                    let v: f32 = buf.trim().parse().map_err(|e| {
                        io::Error::new(io::ErrorKind::InvalidData, format!("bad f32 {:?}: {}", buf, e))
                    })?;
                    cur_row.push(v);
                    buf.clear();
                }
            }
            c if depth == 2 && (c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E')) => {
                buf.push(c);
            }
            _ => {}
        }
    }
    if rows.len() != n_layers {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "layer count mismatch"));
    }
    Ok(rows)
}

pub fn load_blockgate_plan(path: &Path, regime_key: &str, n_layers: usize, n_blocks: usize) -> io::Result<Vec<BlockGateLayerPlan>> {
    let text = std::fs::read_to_string(path)?;
    let pat = format!("\"{}\"", regime_key);
    let pos = text
        .find(&pat)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("missing regime {}", regime_key)))?;
    let sub = &text[pos + pat.len()..];
    let masks = extract_2d_f32(sub, "mask", n_layers, n_blocks)?;
    let alphas = extract_2d_f32(sub, "alpha", n_layers, n_blocks)?;
    let mut out = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let mut active_blocks = Vec::new();
        let mut active_alphas = Vec::new();
        for b in 0..n_blocks {
            if masks[l][b] > 0.5 {
                active_blocks.push(b);
                active_alphas.push(alphas[l][b]);
            }
        }
        out.push(BlockGateLayerPlan {
            active_blocks,
            active_alphas,
            total_blocks: n_blocks,
        });
    }
    Ok(out)
}

pub struct Gemma3Layer {
    pub attn_norm: Vec<f32>,
    pub attn_q_norm: Vec<f32>,
    pub attn_k_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub post_ffw_norm: Vec<f32>,
    pub w_q: QuantMatrix,
    pub w_k: QuantMatrix,
    pub w_v: QuantMatrix,
    pub w_o: QuantMatrix,
    pub w_gate: QuantMatrix,
    pub w_up: QuantMatrix,
    pub w_down: QuantMatrix,
}

/// Exact tied-head pruning data: per-row L2 norms of
/// the Q8_0 embedding matrix plus a descending-norm visiting
/// order. Query-time bounds are inflated by a safety margin.
pub struct LogitsPruner {
    norms: Vec<f32>,
    order: Vec<u32>,
}

static PRUNE_COMPUTED: AtomicU64 = AtomicU64::new(0);
static PRUNE_SKIPPED: AtomicU64 = AtomicU64::new(0);

fn logits_prune_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ELECTRON_LOGITS_PRUNE").is_ok())
}

impl LogitsPruner {
    fn build(mat: &QuantMatrix, raw: &[u8]) -> Self {
        let slice = mat.raw(raw);
        let bpr = mat.cols / 32;
        let lut = f16_lut();
        let mut norms = vec![0.0f32; mat.rows];
        for r in 0..mat.rows {
            let mut ss = 0.0f64;
            let row_off = r * bpr * 34;
            for b in 0..bpr {
                let bo = row_off + b * 34;
                let d = lut[u16::from_le_bytes([slice[bo], slice[bo + 1]]) as usize] as f64;
                let mut qs = 0.0f64;
                for k in 0..32 {
                    let v = slice[bo + 2 + k] as i8 as f64;
                    qs += v * v;
                }
                ss += d * d * qs;
            }
            norms[r] = ss.sqrt() as f32;
        }
        let mut order: Vec<u32> = (0..mat.rows as u32).collect();
        order.sort_unstable_by(|&a, &b| {
            norms[b as usize]
                .partial_cmp(&norms[a as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Self { norms, order }
    }

    /// Fill logits with exact values for the provable top-40 rows
    /// (descending-bound visit order, break when the next bound
    /// cannot reach the current 40th-best logit) and NEG_INFINITY
    /// elsewhere. Per-row math mirrors the fused dispatch path.
    fn compute_trimmed(&self, mat: &QuantMatrix, raw: &[u8], x: &[f32], logits: &mut [f32], avx2: bool) {
        let slice = mat.raw(raw);
        let bpr = mat.cols / 32;
        let lut = f16_lut();
        let mut xd: Vec<f32> = Vec::new();
        let mut xq: Vec<[i8; 32]> = Vec::new();
        quantize_act_q8(x, &mut xd, &mut xq);
        let xnorm = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt() as f32;
        for l in logits.iter_mut() {
            *l = f32::NEG_INFINITY;
        }
        let mut top: Vec<f32> = Vec::with_capacity(41);
        let mut computed = 0u64;
        for &r in &self.order {
            let bound = self.norms[r as usize] * xnorm * 1.001 + 0.01;
            if top.len() >= 40 && bound < top[39] {
                break;
            }
            let row_off = r as usize * bpr * 34;
            let mut acc = 0.0f32;
            for b in 0..bpr {
                let bo = row_off + b * 34;
                let db = u16::from_le_bytes([slice[bo], slice[bo + 1]]);
                let bd = dot_i8_block32(slice[bo + 2..].as_ptr() as *const i8, xq[b].as_ptr(), avx2);
                acc += (lut[db as usize] * xd[b]) * (bd as f32);
            }
            logits[r as usize] = acc;
            computed += 1;
            if top.len() < 40 || acc > top[top.len() - 1] {
                let pos = top.iter().position(|&v| acc > v).unwrap_or(top.len());
                top.insert(pos, acc);
                if top.len() > 40 {
                    top.pop();
                }
            }
        }
        PRUNE_COMPUTED.fetch_add(computed, Ordering::Relaxed);
        PRUNE_SKIPPED.fetch_add((self.order.len() as u64).saturating_sub(computed), Ordering::Relaxed);
    }
}

pub struct Gemma3Model {
    pub cfg: Gemma3Config,
    pub store: BackingStore,
    pub token_embd: QuantMatrix,
    pub logits_pruner: Option<LogitsPruner>,
    pub output_norm: Vec<f32>,
    pub layers: Vec<Gemma3Layer>,
    pub vocab: Vec<String>,
    pub vocab_map: HashMap<String, usize>,
    pub vocab_scores: Vec<f32>,
    pub rope_local_cos: Vec<f32>,
    pub rope_local_sin: Vec<f32>,
    pub rope_global_cos: Vec<f32>,
    pub rope_global_sin: Vec<f32>,
}

fn build_rope_tables(max_ctx: usize, head_dim: usize, base: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos_v = vec![0.0f32; max_ctx * half];
    let mut sin_v = vec![0.0f32; max_ctx * half];
    for i in 0..half {
        let freq = 1.0f32 / base.powf((2 * i) as f32 / head_dim as f32);
        for pos in 0..max_ctx {
            let (s, c) = ((pos as f32) * freq).sin_cos();
            cos_v[pos * half + i] = c;
            sin_v[pos * half + i] = s;
        }
    }
    (cos_v, sin_v)
}

fn load_gguf_f32(g: &Gguf, name: &str) -> io::Result<Vec<f32>> {
    let (info, slice) = g.tensor_bytes(name)?;
    if info.ty != GgmlType::F32 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{} not F32", name)));
    }
    Ok(slice
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

impl Gemma3Model {
    pub fn load(path: &Path, precompute_abft: bool) -> io::Result<Self> {
        let _ = f16_lut();
        let is_elp4 = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("elp4"))
            .unwrap_or(false);
        if is_elp4 {
            Self::load_elp4(path, precompute_abft)
        } else {
            Self::load_gguf(path, precompute_abft)
        }
    }

    pub fn load_gguf(path: &Path, precompute_abft: bool) -> io::Result<Self> {
        let g = Gguf::open(path)?;
        let u = |k: &str, def: u32| g.metadata.get_u32(k).unwrap_or(def) as usize;
        let vocab = g.metadata.get_array_str("tokenizer.ggml.tokens").unwrap_or_default();
        let vocab_scores = g.metadata.get_array_f32("tokenizer.ggml.scores").unwrap_or_default();
        let cfg = Gemma3Config {
            n_layers: u("gemma3.block_count", 18),
            n_ctx: u("gemma3.context_length", 32768).min(8192), // was .min(512): RoPE tables built for 512 positions panicked at pos 512
            n_embd: u("gemma3.embedding_length", 640),
            n_ff: u("gemma3.feed_forward_length", 2048),
            n_head: u("gemma3.attention.head_count", 4),
            n_kv_head: u("gemma3.attention.head_count_kv", 1),
            head_dim: u("gemma3.attention.key_length", 256),
            sliding_window: u("gemma3.attention.sliding_window", 512),
            rope_global_base: g.metadata.get_f32("gemma3.rope.freq_base").unwrap_or(1_000_000.0),
            rope_local_base: 10_000.0,
            norm_eps: g.metadata.get_f32("gemma3.attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            n_vocab: vocab.len(),
        };
        let mut vocab_map = HashMap::with_capacity(vocab.len());
        for (i, s) in vocab.iter().enumerate() {
            vocab_map.entry(s.clone()).or_insert(i);
        }
        let token_embd = QuantMatrix::from_gguf(&g, "token_embd.weight", false)?;
        // Pruner build is env-gated with use: measured ineffective
        // (9v) and the norm precompute costs load time otherwise.
        let logits_pruner = if logits_prune_enabled() && token_embd.fmt == WeightFormat::Q80 {
            Some(LogitsPruner::build(&token_embd, g.raw_slice()))
        } else {
            None
        };
        let output_norm = load_gguf_f32(&g, "output_norm.weight")?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            layers.push(Gemma3Layer {
                attn_norm: load_gguf_f32(&g, &format!("blk.{}.attn_norm.weight", l))?,
                attn_q_norm: load_gguf_f32(&g, &format!("blk.{}.attn_q_norm.weight", l))?,
                attn_k_norm: load_gguf_f32(&g, &format!("blk.{}.attn_k_norm.weight", l))?,
                post_attn_norm: load_gguf_f32(&g, &format!("blk.{}.post_attention_norm.weight", l))?,
                ffn_norm: load_gguf_f32(&g, &format!("blk.{}.ffn_norm.weight", l))?,
                post_ffw_norm: load_gguf_f32(&g, &format!("blk.{}.post_ffw_norm.weight", l))?,
                w_q: QuantMatrix::from_gguf(&g, &format!("blk.{}.attn_q.weight", l), precompute_abft)?,
                w_k: QuantMatrix::from_gguf(&g, &format!("blk.{}.attn_k.weight", l), precompute_abft)?,
                w_v: QuantMatrix::from_gguf(&g, &format!("blk.{}.attn_v.weight", l), precompute_abft)?,
                w_o: QuantMatrix::from_gguf(&g, &format!("blk.{}.attn_output.weight", l), precompute_abft)?,
                w_gate: QuantMatrix::from_gguf(&g, &format!("blk.{}.ffn_gate.weight", l), precompute_abft)?,
                w_up: QuantMatrix::from_gguf(&g, &format!("blk.{}.ffn_up.weight", l), precompute_abft)?,
                w_down: QuantMatrix::from_gguf(&g, &format!("blk.{}.ffn_down.weight", l), precompute_abft)?,
            });
        }
        let (rope_local_cos, rope_local_sin) = build_rope_tables(cfg.n_ctx, cfg.head_dim, cfg.rope_local_base);
        let (rope_global_cos, rope_global_sin) = build_rope_tables(cfg.n_ctx, cfg.head_dim, cfg.rope_global_base);
        Ok(Self {
            cfg,
            store: BackingStore::Gguf(g),
            token_embd,
            logits_pruner,
            output_norm,
            layers,
            vocab,
            vocab_map,
            vocab_scores,
            rope_local_cos,
            rope_local_sin,
            rope_global_cos,
            rope_global_sin,
        })
    }

    pub fn load_elp4(path: &Path, load_abft: bool) -> io::Result<Self> {
        let ed = Elp4File::open(path)?;
        let c = &ed.cfg;
        let cfg = Gemma3Config {
            n_layers: c.n_layers,
            n_ctx: c.n_ctx.min(8192),
            n_embd: c.n_embd,
            n_ff: c.n_ff,
            n_head: c.n_head,
            n_kv_head: c.n_kv_head,
            head_dim: c.head_dim,
            sliding_window: c.sliding_window,
            rope_global_base: c.rope_global_base,
            rope_local_base: c.rope_local_base,
            norm_eps: c.norm_eps,
            n_vocab: ed.vocab.len(),
        };
        let vocab = ed.vocab.clone();
        let mut vocab_map = HashMap::with_capacity(vocab.len());
        for (i, s) in vocab.iter().enumerate() {
            vocab_map.entry(s.clone()).or_insert(i);
        }
        let token_embd = QuantMatrix::from_elp4(&ed, "token_embd.weight", false)?;
        let output_norm = ed.f32_vec("output_norm.weight")?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            layers.push(Gemma3Layer {
                attn_norm: ed.f32_vec(&format!("blk.{}.attn_norm.weight", l))?,
                attn_q_norm: ed.f32_vec(&format!("blk.{}.attn_q_norm.weight", l))?,
                attn_k_norm: ed.f32_vec(&format!("blk.{}.attn_k_norm.weight", l))?,
                post_attn_norm: ed.f32_vec(&format!("blk.{}.post_attention_norm.weight", l))?,
                ffn_norm: ed.f32_vec(&format!("blk.{}.ffn_norm.weight", l))?,
                post_ffw_norm: ed.f32_vec(&format!("blk.{}.post_ffw_norm.weight", l))?,
                w_q: QuantMatrix::from_elp4(&ed, &format!("blk.{}.attn_q.weight", l), load_abft)?,
                w_k: QuantMatrix::from_elp4(&ed, &format!("blk.{}.attn_k.weight", l), load_abft)?,
                w_v: QuantMatrix::from_elp4(&ed, &format!("blk.{}.attn_v.weight", l), load_abft)?,
                w_o: QuantMatrix::from_elp4(&ed, &format!("blk.{}.attn_output.weight", l), load_abft)?,
                w_gate: QuantMatrix::from_elp4(&ed, &format!("blk.{}.ffn_gate.weight", l), load_abft)?,
                w_up: QuantMatrix::from_elp4(&ed, &format!("blk.{}.ffn_up.weight", l), load_abft)?,
                w_down: QuantMatrix::from_elp4(&ed, &format!("blk.{}.ffn_down.weight", l), load_abft)?,
            });
        }
        let (rope_local_cos, rope_local_sin) = build_rope_tables(cfg.n_ctx, cfg.head_dim, cfg.rope_local_base);
        let (rope_global_cos, rope_global_sin) = build_rope_tables(cfg.n_ctx, cfg.head_dim, cfg.rope_global_base);
        Ok(Self {
            cfg,
            store: BackingStore::Elp4(ed),
            token_embd,
            logits_pruner: None,
            output_norm,
            layers,
            vocab,
            vocab_map,
            vocab_scores: Vec::new(),
            rope_local_cos,
            rope_local_sin,
            rope_global_cos,
            rope_global_sin,
        })
    }

    pub fn new_kv(&self, max_ctx: usize, mode: KvCacheMode) -> KvCache {
        KvCache::new(self.cfg.n_layers, self.cfg.n_kv_head * self.cfg.head_dim, max_ctx, mode)
    }

    fn encode_text_spm(&self, sp: &str) -> Vec<usize> {
        use std::cmp::{Ordering, Reverse};
        use std::collections::BinaryHeap;

        #[derive(Clone, Copy)]
        struct SpmSym {
            start: usize,
            end: usize,
            prev: usize,
            next: usize,
            tid: usize,
            rev: u32,
            mergeable: bool,
        }
        #[derive(Clone, Copy, PartialEq)]
        struct OrdF32(f32);
        impl Eq for OrdF32 {}
        impl PartialOrd for OrdF32 {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for OrdF32 {
            fn cmp(&self, other: &Self) -> Ordering {
                self.0.total_cmp(&other.0)
            }
        }

        const NONE: usize = usize::MAX;
        let mut syms: Vec<SpmSym> = Vec::with_capacity(sp.len());
        let mut off = 0usize;
        for ch in sp.chars() {
            let clen = ch.len_utf8();
            let s = &sp[off..off + clen];
            if let Some(&tid) = self.vocab_map.get(s) {
                let idx = syms.len();
                syms.push(SpmSym {
                    start: off,
                    end: off + clen,
                    prev: if idx > 0 { idx - 1 } else { NONE },
                    next: NONE,
                    tid,
                    rev: 0,
                    mergeable: true,
                });
                if idx > 0 {
                    syms[idx - 1].next = idx;
                }
            } else {
                for &b in s.as_bytes() {
                    let hex = format!("<0x{:02X}>", b);
                    let tid = self.vocab_map.get(&hex).copied().unwrap_or(3);
                    let idx = syms.len();
                    syms.push(SpmSym {
                        start: off,
                        end: off + clen,
                        prev: if idx > 0 { idx - 1 } else { NONE },
                        next: NONE,
                        tid,
                        rev: 0,
                        mergeable: false,
                    });
                    if idx > 0 {
                        syms[idx - 1].next = idx;
                    }
                }
            }
            off += clen;
        }
        if syms.len() <= 1 {
            return syms.into_iter().map(|s| s.tid).collect();
        }
        let mut alive = vec![true; syms.len()];
        let mut heap: BinaryHeap<(OrdF32, Reverse<usize>, usize, usize, u32, u32)> =
            BinaryHeap::with_capacity(syms.len() * 2);
        let try_push = |l: usize,
                        r: usize,
                        syms: &[SpmSym],
                        heap: &mut BinaryHeap<(OrdF32, Reverse<usize>, usize, usize, u32, u32)>| {
            if l == NONE || r == NONE || !syms[l].mergeable || !syms[r].mergeable {
                return;
            }
            if let Some(&tid) = self.vocab_map.get(&sp[syms[l].start..syms[r].end]) {
                let sc = self.vocab_scores.get(tid).copied().unwrap_or(f32::NEG_INFINITY);
                heap.push((OrdF32(sc), Reverse(l), l, r, syms[l].rev, syms[r].rev));
            }
        };
        for i in 0..syms.len() - 1 {
            try_push(i, i + 1, &syms, &mut heap);
        }
        while let Some((_, _, l, r, lr, rr)) = heap.pop() {
            if !alive[l] || !alive[r] || syms[l].next != r || syms[l].rev != lr || syms[r].rev != rr {
                continue;
            }
            let Some(&tid) = self.vocab_map.get(&sp[syms[l].start..syms[r].end]) else {
                continue;
            };
            let rn = syms[r].next;
            syms[l].end = syms[r].end;
            syms[l].tid = tid;
            syms[l].rev += 1;
            syms[l].next = rn;
            alive[r] = false;
            if rn != NONE {
                syms[rn].prev = l;
            }
            let lp = syms[l].prev;
            try_push(lp, l, &syms, &mut heap);
            try_push(l, rn, &syms, &mut heap);
        }
        let mut out = Vec::with_capacity(syms.len() / 2 + 1);
        let mut cur = 0usize;
        while cur != NONE {
            if alive[cur] {
                out.push(syms[cur].tid);
            }
            cur = syms[cur].next;
        }
        out
    }

    pub fn encode_text_dp(&self, text: &str) -> Vec<usize> {
        let sp = text.replace(' ', "\u{2581}");
        if self.vocab_scores.len() == self.vocab.len() && !self.vocab_scores.is_empty() {
            return self.encode_text_spm(&sp);
        }
        let n = sp.len();
        let mut dp_cost = vec![usize::MAX / 2; n + 1];
        let mut dp_tok = vec![0usize; n + 1];
        let mut dp_prev = vec![0usize; n + 1];
        dp_cost[0] = 0;

        let mut i = 0usize;
        while i < n {
            if !sp.is_char_boundary(i) || dp_cost[i] >= usize::MAX / 4 {
                i += 1;
                continue;
            }
            let max_end = (i + 32).min(n);
            for j in (i + 1)..=max_end {
                if !sp.is_char_boundary(j) {
                    continue;
                }
                if let Some(&tid) = self.vocab_map.get(&sp[i..j]) {
                    if dp_cost[i] + 1 < dp_cost[j] {
                        dp_cost[j] = dp_cost[i] + 1;
                        dp_tok[j] = tid;
                        dp_prev[j] = i;
                    }
                }
            }
            if dp_cost[i] < usize::MAX / 4 {
                if let Some(ch) = sp[i..].chars().next() {
                    let clen = ch.len_utf8();
                    if dp_cost[i + clen] >= usize::MAX / 4 {
                        let bytes = &sp.as_bytes()[i..i + clen];
                        let mut ok = true;
                        let mut tids = [0usize; 4];
                        for (k, &b) in bytes.iter().enumerate() {
                            let hex = format!("<0x{:02X}>", b);
                            if let Some(&tid) = self.vocab_map.get(&hex) {
                                tids[k] = tid;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            for k in 0..clen {
                                let nc = dp_cost[i + k] + 100;
                                if nc < dp_cost[i + k + 1] {
                                    dp_cost[i + k + 1] = nc;
                                    dp_tok[i + k + 1] = tids[k];
                                    dp_prev[i + k + 1] = i + k;
                                }
                            }
                        }
                    }
                }
            }
            i += 1;
        }
        let mut out = Vec::new();
        let mut cur = n;
        while cur > 0 {
            out.push(dp_tok[cur]);
            cur = dp_prev[cur];
        }
        out.reverse();
        out
    }

    pub fn encode_chat_turn(&self, user_prompt: &str) -> Vec<usize> {
        let bos = self.vocab_map.get("<bos>").copied().unwrap_or(2);
        let sot = self.vocab_map.get("<start_of_turn>").copied().unwrap_or(105);
        let eot = self.vocab_map.get("<end_of_turn>").copied().unwrap_or(106);
        let nl = self
            .vocab_map
            .get("\n")
            .or_else(|| self.vocab_map.get("<0x0A>"))
            .copied()
            .unwrap_or(107);
        let mut ids = vec![bos, sot];
        ids.extend(self.encode_text_dp("user"));
        ids.push(nl);
        ids.extend(self.encode_text_dp(user_prompt));
        ids.push(eot);
        ids.push(nl);
        ids.push(sot);
        ids.extend(self.encode_text_dp("model"));
        ids.push(nl);
        ids
    }

    pub fn decode_tokens(&self, ids: &[usize]) -> String {
        let mut out = String::new();
        for &id in ids {
            if let Some(tok) = self.vocab.get(id) {
                if tok == "<end_of_turn>" || tok == "<eos>" {
                    break;
                }
                if tok == "<0x0A>" {
                    out.push('\n');
                } else {
                    out.push_str(&tok.replace('\u{2581}', " "));
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecMode {
    Q8Avx2F32,
    Q8W8A8Raw,
    Q8W8A8FusedAbft,
    BlockGateSparseAvx2,
    Base4F32,
    Base4Abft,
    Base4CoarseDrop,
}

#[derive(Debug, Default, Clone)]
pub struct ForwardStats {
    pub abft_checks_passed: usize,
    pub abft_checks_failed: usize,
    pub abft_faults_healed: usize,
    pub total_ffn_blocks: usize,
    pub skipped_ffn_blocks: usize,
}

#[derive(Debug, Clone, Copy)]
pub enum InjectFaultKind {
    None,
    WeightBitFlip { block: usize, lane: usize },
    ScaleBitFlip { block: usize, bit_mask: u8 },
}

pub struct ScratchBuffers {
    pub x: Vec<f32>,
    pub x_norm: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub norm_head: Vec<f32>,
    pub ctx: Vec<f32>,
    pub attn_proj: Vec<f32>,
    pub post_buf: Vec<f32>,
    pub f_norm: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub ffn_proj: Vec<f32>,
    pub x_final: Vec<f32>,
    pub logits: Vec<f32>,
    pub x_d: Vec<f32>,
    pub x_q: Vec<[i8; 32]>,
    pub h_act: Vec<f32>,
    pub scores: Vec<f32>,
}

impl ScratchBuffers {
    pub fn new(cfg: &Gemma3Config) -> Self {
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_kv_head * cfg.head_dim;
        let max_blk = cfg.n_ff.max(q_dim) / 32;
        Self {
            x: vec![0.0; cfg.n_embd],
            x_norm: vec![0.0; cfg.n_embd],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            norm_head: vec![0.0; cfg.head_dim],
            ctx: vec![0.0; q_dim],
            attn_proj: vec![0.0; cfg.n_embd],
            post_buf: vec![0.0; cfg.n_embd],
            f_norm: vec![0.0; cfg.n_embd],
            gate: vec![0.0; cfg.n_ff],
            up: vec![0.0; cfg.n_ff],
            ffn_proj: vec![0.0; cfg.n_embd],
            x_final: vec![0.0; cfg.n_embd],
            logits: vec![0.0; cfg.n_vocab],
            x_d: Vec::with_capacity(max_blk),
            x_q: Vec::with_capacity(max_blk),
            h_act: vec![0.0; cfg.n_ff],
            scores: vec![0.0; cfg.n_ctx],
        }
    }
}

#[inline]
pub(crate) fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0f32 / (ss + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    let k = (2.0f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (k * (x + 0.044715 * x * x * x)).tanh())
}

#[inline]
pub(crate) fn apply_rope_table(v: &mut [f32], head_dim: usize, pos: usize, cos_tab: &[f32], sin_tab: &[f32]) {
    let half = head_dim / 2;
    let c_row = &cos_tab[pos * half..pos * half + half];
    let s_row = &sin_tab[pos * half..pos * half + half];
    for chunk in v.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let c = c_row[i];
            let s = s_row[i];
            let a = chunk[i];
            let b = chunk[i + half];
            chunk[i] = a * c - b * s;
            chunk[i + half] = a * s + b * c;
        }
    }
}

pub(crate) fn dequant_row(mat: &QuantMatrix, raw_file: &[u8], row: usize, out: &mut [f32]) {
    let slice = mat.raw(raw_file);
    let bpr = mat.cols / 32;
    let lut = f16_lut();
    match mat.fmt {
        WeightFormat::Q80 => {
            let row_off = row * bpr * 34;
            for b in 0..bpr {
                let bo = row_off + b * 34;
                let d = lut[u16::from_le_bytes([slice[bo], slice[bo + 1]]) as usize];
                let base = b * 32;
                for k in 0..32 {
                    out[base + k] = ((slice[bo + 2 + k] as i8) as f32) * d;
                }
            }
        }
        WeightFormat::Q40 => {
            let row_off = row * bpr * 18;
            for b in 0..bpr {
                let bo = row_off + b * 18;
                let d = lut[u16::from_le_bytes([slice[bo], slice[bo + 1]]) as usize];
                let base = b * 32;
                for j in 0..16 {
                    let q = slice[bo + 2 + j];
                    out[base + j] = (((q & 0x0F) as i32 - 8) as f32) * d;
                    out[base + j + 16] = (((q >> 4) as i32 - 8) as f32) * d;
                }
            }
        }
        WeightFormat::Q50 => {
            let row_off = row * bpr * 22;
            for b in 0..bpr {
                let bo = row_off + b * 22;
                let d = lut[u16::from_le_bytes([slice[bo], slice[bo + 1]]) as usize];
                let qh = u32::from_le_bytes([slice[bo + 2], slice[bo + 3], slice[bo + 4], slice[bo + 5]]);
                let base = b * 32;
                for j in 0..16 {
                    let q = slice[bo + 6 + j];
                    let xh0 = (((qh >> j) & 1) << 4) as i32;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
                    out[base + j] = ((((q & 0x0F) as i32 | xh0) - 16) as f32) * d;
                    out[base + j + 16] = ((((q >> 4) as i32 | xh1) - 16) as f32) * d;
                }
            }
        }
        WeightFormat::Q4K => {
            let sbpr = mat.cols / 256;
            let row_off = row * sbpr * 144;
            for b in 0..sbpr {
                let bo = row_off + b * 144;
                let d = lut[u16::from_le_bytes([slice[bo], slice[bo + 1]]) as usize];
                let dmin = lut[u16::from_le_bytes([slice[bo + 2], slice[bo + 3]]) as usize];
                let scales = &slice[bo + 4..bo + 16];
                let qs = &slice[bo + 16..bo + 144];
                let base = b * 256;
                for n in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(2 * n, scales);
                    let (sc2, m2) = get_scale_min_k4(2 * n + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let dm1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let dm2 = dmin * (m2 as f32);
                    for l in 0..32 {
                        let q = qs[n * 32 + l];
                        out[base + n * 64 + l] = d1 * ((q & 0x0F) as f32) - dm1;
                        out[base + n * 64 + 32 + l] = d2 * ((q >> 4) as f32) - dm2;
                    }
                }
            }
        }
        WeightFormat::Q6K => {
            let sbpr = mat.cols / 256;
            let row_off = row * sbpr * 210;
            for b in 0..sbpr {
                let bo = row_off + b * 210;
                let ql = &slice[bo..bo + 128];
                let qh = &slice[bo + 128..bo + 192];
                let sc = &slice[bo + 192..bo + 208];
                let d = lut[u16::from_le_bytes([slice[bo + 208], slice[bo + 209]]) as usize];
                let base = b * 256;
                for n in 0..2 {
                    let qln = &ql[n * 64..n * 64 + 64];
                    let qhn = &qh[n * 32..n * 32 + 32];
                    let scn = &sc[n * 8..n * 8 + 8];
                    let yb = base + n * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let h = qhn[l];
                        let q1 = ((qln[l] & 0x0F) | (((h >> 0) & 3) << 4)) as i32 - 32;
                        let q2 = ((qln[l + 32] & 0x0F) | (((h >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((qln[l] >> 4) | (((h >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((qln[l + 32] >> 4) | (((h >> 6) & 3) << 4)) as i32 - 32;
                        out[yb + l] = d * ((scn[is] as i8) as f32) * (q1 as f32);
                        out[yb + l + 32] = d * ((scn[is + 2] as i8) as f32) * (q2 as f32);
                        out[yb + l + 64] = d * ((scn[is + 4] as i8) as f32) * (q3 as f32);
                        out[yb + l + 96] = d * ((scn[is + 6] as i8) as f32) * (q4 as f32);
                    }
                }
            }
        }
        WeightFormat::P42 => {
            let row_off = row * bpr * 18;
            for b in 0..bpr {
                let bo = row_off + b * 18;
                let d = lut[u16::from_le_bytes([slice[bo], slice[bo + 1]]) as usize];
                let base = b * 32;
                for j in 0..8 {
                    let d1 = &P4_DIGIT_LUT[slice[bo + 2 + j] as usize];
                    let d0 = &P4_DIGIT_LUT[slice[bo + 10 + j] as usize];
                    for lane in 0..4 {
                        out[base + j * 4 + lane] = ((4 * d1[lane] + d0[lane]) as f32) * d;
                    }
                }
            }
        }
        WeightFormat::P43 => {
            let row_off = row * bpr * 26;
            for b in 0..bpr {
                let bo = row_off + b * 26;
                let d = lut[u16::from_le_bytes([slice[bo], slice[bo + 1]]) as usize];
                let base = b * 32;
                for j in 0..8 {
                    let d2 = &P4_DIGIT_LUT[slice[bo + 2 + j] as usize];
                    let d1 = &P4_DIGIT_LUT[slice[bo + 10 + j] as usize];
                    let d0 = &P4_DIGIT_LUT[slice[bo + 18 + j] as usize];
                    for lane in 0..4 {
                        out[base + j * 4 + lane] = ((16 * d2[lane] + 4 * d1[lane] + d0[lane]) as f32) * d;
                    }
                }
            }
        }
    }
}

fn matvec_q8_f32(mat: &QuantMatrix, slice: &[u8], x: &[f32], out: &mut [f32], pool: &ThreadPool, avx2_fma: bool) {
    let bpr = mat.cols / 32;
    let out_ptr_usize = out.as_mut_ptr() as usize;
    let lut = f16_lut();
    pool.parallel_for(mat.rows, &|r0, r1| {
        let out_ptr = out_ptr_usize as *mut f32;
        #[cfg(target_arch = "x86_64")]
        if avx2_fma {
            unsafe { matvec_q8_f32_shard_avx2(slice, bpr, r0, r1, x, out_ptr, lut) };
            return;
        }
        for r in r0..r1 {
            let row_off = r * bpr * 34;
            let mut acc = 0.0f32;
            for b in 0..bpr {
                let bo = row_off + b * 34;
                acc += dot_q8_f32_block32(&slice[bo..bo + 34], &x[b * 32..b * 32 + 32], avx2_fma);
            }
            unsafe { *out_ptr.add(r) = acc };
        }
    });
}

/// Execute a single quantized matrix slice `[lr0..lr1)` using pre-quantized Q8 activations.
/// `x_sum32`, `x_sum16`, and `xd_bs8` are only read when `mat.fmt` is `Q40`, `Q50`, `Q4K`, or `Q6K`.
#[allow(clippy::too_many_arguments)]
unsafe fn matvec_quant_rows(
    fmt: WeightFormat,
    slice: &[u8],
    cols: usize,
    lr0: usize,
    lr1: usize,
    x_d: &[f32],
    x_q: &[[i8; 32]],
    x_sum32: &[i32],
    x_sum16: &[i32],
    xd_bs8: &[f32],
    out_ptr: *mut f32,
    lut: &[f32; 65536],
    avx2_fma: bool,
    kind: u8,
    is_head: bool,
) {
    let bpr = cols / 32;
    let sbpr = cols / 256;
    #[cfg(target_arch = "x86_64")]
    if avx2_fma {
        match fmt {
            WeightFormat::Q80 => {
                if is_head {
                    if kind == 10 {
                        matvec_q8_w8a8_gemm8_fast_avx2(slice, bpr, lr0, lr1, x_d, x_q, out_ptr, lut);
                    } else {
                        matvec_q8_w8a8_head_fast_avx2(slice, bpr, lr0, lr1, x_d, x_q, out_ptr, lut);
                    }
                } else {
                    match kind {
                        9 | 13 => matvec_q8_w8a8_gemmrg_avx2(slice, bpr, lr0, lr1, x_d, x_q, out_ptr, lut),
                        10 => matvec_q8_w8a8_gemm8_fast_avx2(slice, bpr, lr0, lr1, x_d, x_q, out_ptr, lut),
                        11 => matvec_q8_w8a8_head_fast_avx2(slice, bpr, lr0, lr1, x_d, x_q, out_ptr, lut),
                        _ => {
                            let _ = matvec_q8_w8a8_shard_avx2(slice, bpr, lr0, lr1, x_d, x_q, out_ptr, lut, false);
                        }
                    }
                }
                return;
            }
            WeightFormat::Q40 => {
                matvec_q4_0_head_fast_avx2(slice, bpr, lr0, lr1, x_d, x_q, xd_bs8, out_ptr, lut);
                return;
            }
            WeightFormat::Q50 => {
                matvec_q5_0_w8a8_avx2(slice, bpr, lr0, lr1, x_d, x_q, x_sum32, out_ptr, lut);
                return;
            }
            WeightFormat::Q4K => {
                matvec_q4_k_w8a8_avx2(slice, sbpr, lr0, lr1, x_d, x_q, x_sum32, out_ptr, lut);
                return;
            }
            WeightFormat::Q6K => {
                matvec_q6_k_w8a8_avx2(slice, sbpr, lr0, lr1, x_d, x_q, x_sum16, out_ptr, lut);
                return;
            }
            WeightFormat::P43 => {
                let _ = matvec_p4_3_shard_avx2(slice, bpr, lr0, lr1, x_d, x_q, out_ptr, lut, false, false);
                return;
            }
            WeightFormat::P42 => {}
        }
    }
    match fmt {
        WeightFormat::Q80 => {
            for r in lr0..lr1 {
                let row_off = r * bpr * 34;
                let mut acc = 0.0f32;
                for b in 0..bpr {
                    let bo = row_off + b * 34;
                    let db = u16::from_le_bytes([slice[bo], slice[bo + 1]]);
                    let bd = dot_i8_block32(slice[bo + 2..].as_ptr() as *const i8, x_q[b].as_ptr(), avx2_fma);
                    acc += (lut[db as usize] * x_d[b]) * (bd as f32);
                }
                *out_ptr.add(r) = acc;
            }
        }
        WeightFormat::Q40 => {
            for r in lr0..lr1 {
                let row_off = r * bpr * 18;
                let mut acc = 0.0f32;
                for b in 0..bpr {
                    let bo = row_off + b * 18;
                    acc += dot_q4_0_q8_block32(&slice[bo..bo + 18], &x_q[b], x_d[b], x_sum32[b]);
                }
                *out_ptr.add(r) = acc;
            }
        }
        WeightFormat::Q50 => {
            for r in lr0..lr1 {
                let row_off = r * bpr * 22;
                let mut acc = 0.0f32;
                for b in 0..bpr {
                    let bo = row_off + b * 22;
                    acc += dot_q5_0_q8_block32(&slice[bo..bo + 22], &x_q[b], x_d[b], x_sum32[b]);
                }
                *out_ptr.add(r) = acc;
            }
        }
        WeightFormat::Q4K => {
            for r in lr0..lr1 {
                let row_off = r * sbpr * 144;
                let mut acc = 0.0f32;
                for b in 0..sbpr {
                    let bo = row_off + b * 144;
                    acc += dot_q4_k_q8_block256(&slice[bo..bo + 144], &x_q[b * 8..b * 8 + 8], &x_d[b * 8..b * 8 + 8], &x_sum32[b * 8..b * 8 + 8]);
                }
                *out_ptr.add(r) = acc;
            }
        }
        WeightFormat::Q6K => {
            for r in lr0..lr1 {
                let row_off = r * sbpr * 210;
                let mut acc = 0.0f32;
                for b in 0..sbpr {
                    let bo = row_off + b * 210;
                    acc += dot_q6_k_q8_block256(&slice[bo..bo + 210], &x_q[b * 8..b * 8 + 8], &x_d[b * 8..b * 8 + 8], &x_sum16[b * 16..b * 16 + 16]);
                }
                *out_ptr.add(r) = acc;
            }
        }
        WeightFormat::P43 => {
            for r in lr0..lr1 {
                let row_off = r * bpr * 26;
                let mut acc = 0.0f32;
                for b in 0..bpr {
                    let bo = row_off + b * 26;
                    let db = u16::from_le_bytes([slice[bo], slice[bo + 1]]);
                    let bd = dot_p4_3_q8_block32(&slice[bo..bo + 26], &x_q[b], false, avx2_fma);
                    acc += (lut[db as usize] * x_d[b]) * (bd as f32);
                }
                *out_ptr.add(r) = acc;
            }
        }
        WeightFormat::P42 => {
            for r in lr0..lr1 {
                let row_off = r * bpr * 18;
                let mut acc = 0.0f32;
                for b in 0..bpr {
                    let bo = row_off + b * 18;
                    let db = u16::from_le_bytes([slice[bo], slice[bo + 1]]);
                    let bd = dot_p4_2_q8_block32(&slice[bo..bo + 18], &x_q[b], false, avx2_fma);
                    acc += (lut[db as usize] * x_d[b]) * (bd as f32);
                }
                *out_ptr.add(r) = acc;
            }
        }
    }
}

fn prepare_q8_sums_from_xq(x_d: &[f32], x_q: &[[i8; 32]]) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let mut sum32 = Vec::with_capacity(x_q.len());
    let mut sum16 = Vec::with_capacity(x_q.len() * 2);
    let mut bs8 = Vec::with_capacity(x_q.len());
    for (b, blk) in x_q.iter().enumerate() {
        let mut s0 = 0i32;
        let mut s1 = 0i32;
        for k in 0..16 {
            s0 += blk[k] as i32;
        }
        for k in 16..32 {
            s1 += blk[k] as i32;
        }
        let s32 = s0 + s1;
        sum32.push(s32);
        sum16.push(s0);
        sum16.push(s1);
        bs8.push(8.0 * x_d[b] * (s32 as f32));
    }
    (sum32, sum16, bs8)
}

fn matvec_fused_int(
    mat: &QuantMatrix,
    slice: &[u8],
    x_d: &[f32],
    x_q: &[[i8; 32]],
    out: &mut [f32],
    pool: &ThreadPool,
    avx2_fma: bool,
    abft_audit: bool,
    coarse_only: bool,
    stats: &mut ForwardStats,
) -> bool {
    let bpr = mat.cols / 32;
    let do_abft = abft_audit && !mat.weight_col_sum_i64.is_empty() && !coarse_only;
    let lhs_total = AtomicI64::new(0);
    let ssum_total = AtomicI64::new(0);
    let out_ptr_usize = out.as_mut_ptr() as usize;
    let lut = f16_lut();

    match mat.fmt {
        WeightFormat::Q40 | WeightFormat::Q50 | WeightFormat::Q4K | WeightFormat::Q6K => {
            let (sum32, sum16, bs8) = prepare_q8_sums_from_xq(x_d, x_q);
            let sum32_ref = &sum32;
            let sum16_ref = &sum16;
            let bs8_ref = &bs8;
            let fmt = mat.fmt;
            let cols = mat.cols;
            let kind = decode_shard_kind();
            pool.parallel_for(mat.rows, &|r0, r1| {
                let out_ptr = out_ptr_usize as *mut f32;
                unsafe {
                    matvec_quant_rows(
                        fmt, slice, cols, r0, r1, x_d, x_q, sum32_ref, sum16_ref, bs8_ref, out_ptr, lut, avx2_fma,
                        kind, false,
                    );
                }
            });
            return true;
        }
        WeightFormat::Q80 => {
            pool.parallel_for(mat.rows, &|r0, r1| {
                let out_ptr = out_ptr_usize as *mut f32;
                #[cfg(target_arch = "x86_64")]
                if avx2_fma {
                    if do_abft {
                        let (sl, ss) = unsafe { matvec_q8_w8a8_shard_avx2(slice, bpr, r0, r1, x_d, x_q, out_ptr, lut, true) };
                        lhs_total.fetch_add(sl, Ordering::Relaxed);
                        ssum_total.fetch_add(ss, Ordering::Relaxed);
                    } else if repack_decode_enabled() {
                        if let Some(rep) = &mat.rep {
                            unsafe { matvec_q8_gemm_rep_avx2(rep, mat.rows, mat.cols, bpr, r0, r1, x_d, x_q, out_ptr, lut) };
                        } else {
                            let _ = unsafe { matvec_q8_w8a8_shard_avx2(slice, bpr, r0, r1, x_d, x_q, out_ptr, lut, false) };
                        }
                    } else {
                        match decode_shard_kind() {
                            2 => {
                                let _ = unsafe { matvec_q8_w8a8_shard2_avx2(slice, bpr, r0, r1, x_d, x_q, out_ptr, lut, false) };
                            }
                            3 => {
                                let _ = unsafe { matvec_q8_w8a8_shardpf_avx2(slice, bpr, r0, r1, x_d, x_q, out_ptr, lut, false) };
                            }
                            5 => {
                                let _ = unsafe { matvec_q8_w8a8_shardsa_avx2(slice, bpr, r0, r1, x_d, x_q, out_ptr, lut, false) };
                            }
                            6 if bpr > 64 => {
                                // Down-projection only (cols > 2048): 8-row lite.
                                unsafe { gemm_q8_w8a8_shard_avx2(slice, bpr, r0, r1, x_d, x_q, out_ptr, lut) };
                            }
                            7 if bpr > 64 => {
                                // Down-projection only: 2-row shard.
                                let _ = unsafe { matvec_q8_w8a8_shard2_avx2(slice, bpr, r0, r1, x_d, x_q, out_ptr, lut, false) };
                            }
                            8 => {
                                // f64-lane GEMM (9ad): near-exact accumulation.
                                unsafe { matvec_q8_w8a8_gemmf64_avx2(slice, bpr, r0, r1, x_d, x_q, out_ptr, lut) };
                            }
                            9 | 13 => {
                                unsafe { matvec_q8_w8a8_gemmrg_avx2(slice, bpr, r0, r1, x_d, x_q, out_ptr, lut) };
                            }
                            10 => {
                                unsafe { matvec_q8_w8a8_gemm8_fast_avx2(slice, bpr, r0, r1, x_d, x_q, out_ptr, lut) };
                            }
                            11 => {
                                unsafe { matvec_q8_w8a8_head_fast_avx2(slice, bpr, r0, r1, x_d, x_q, out_ptr, lut) };
                            }
                            _ => {
                                let _ = unsafe { matvec_q8_w8a8_shard_avx2(slice, bpr, r0, r1, x_d, x_q, out_ptr, lut, false) };
                            }
                        }
                    }
                    return;
                }
                let (mut sl, mut ss) = (0i64, 0i64);
                for r in r0..r1 {
                    let row_off = r * bpr * 34;
                    let mut acc = 0.0f32;
                    let mut ri = 0i64;
                    for b in 0..bpr {
                        let bo = row_off + b * 34;
                        let db = u16::from_le_bytes([slice[bo], slice[bo + 1]]);
                        ss += db as i64;
                        let bd = dot_i8_block32(slice[bo + 2..].as_ptr() as *const i8, x_q[b].as_ptr(), avx2_fma);
                        acc += (lut[db as usize] * x_d[b]) * (bd as f32);
                        ri += bd as i64;
                    }
                    unsafe { *out_ptr.add(r) = acc };
                    sl += ri;
                }
                if do_abft {
                    lhs_total.fetch_add(sl, Ordering::Relaxed);
                    ssum_total.fetch_add(ss, Ordering::Relaxed);
                }
            });
        }
        WeightFormat::P43 => {
            pool.parallel_for(mat.rows, &|r0, r1| {
                let out_ptr = out_ptr_usize as *mut f32;
                #[cfg(target_arch = "x86_64")]
                if avx2_fma {
                    let (sl, ss) = unsafe { matvec_p4_3_shard_avx2(slice, bpr, r0, r1, x_d, x_q, out_ptr, lut, do_abft, coarse_only) };
                    if do_abft {
                        lhs_total.fetch_add(sl, Ordering::Relaxed);
                        ssum_total.fetch_add(ss, Ordering::Relaxed);
                    }
                    return;
                }
                let (mut sl, mut ss) = (0i64, 0i64);
                for r in r0..r1 {
                    let row_off = r * bpr * 26;
                    let mut acc = 0.0f32;
                    let mut ri = 0i64;
                    for b in 0..bpr {
                        let bo = row_off + b * 26;
                        let db = u16::from_le_bytes([slice[bo], slice[bo + 1]]);
                        ss += db as i64;
                        let bd = dot_p4_3_q8_block32(&slice[bo..bo + 26], &x_q[b], coarse_only, avx2_fma);
                        acc += (lut[db as usize] * x_d[b]) * (bd as f32);
                        ri += bd as i64;
                    }
                    unsafe { *out_ptr.add(r) = acc };
                    sl += ri;
                }
                if do_abft {
                    lhs_total.fetch_add(sl, Ordering::Relaxed);
                    ssum_total.fetch_add(ss, Ordering::Relaxed);
                }
            });
        }
        WeightFormat::P42 => {
            pool.parallel_for(mat.rows, &|r0, r1| {
                let out_ptr = out_ptr_usize as *mut f32;
                let (mut sl, mut ss) = (0i64, 0i64);
                for r in r0..r1 {
                    let row_off = r * bpr * 18;
                    let mut acc = 0.0f32;
                    let mut ri = 0i64;
                    for b in 0..bpr {
                        let bo = row_off + b * 18;
                        let db = u16::from_le_bytes([slice[bo], slice[bo + 1]]);
                        ss += db as i64;
                        let bd = dot_p4_2_q8_block32(&slice[bo..bo + 18], &x_q[b], coarse_only, avx2_fma);
                        acc += (lut[db as usize] * x_d[b]) * (bd as f32);
                        ri += bd as i64;
                    }
                    unsafe { *out_ptr.add(r) = acc };
                    sl += ri;
                }
                if do_abft {
                    lhs_total.fetch_add(sl, Ordering::Relaxed);
                    ssum_total.fetch_add(ss, Ordering::Relaxed);
                }
            });
        }
    }

    if !do_abft {
        return true;
    }

    let mut rhs_i64 = 0i64;
    for b in 0..bpr {
        let base = b * 32;
        let xb = &x_q[b];
        for k in 0..32 {
            rhs_i64 += mat.weight_col_sum_i64[base + k] * (xb[k] as i64);
        }
    }

    let lhs = lhs_total.load(Ordering::Relaxed);
    let ssum = ssum_total.load(Ordering::Relaxed);
    if lhs == rhs_i64 && ssum == mat.scale_col_sum_i64 {
        stats.abft_checks_passed += 1;
        true
    } else {
        stats.abft_checks_failed += 1;
        false
    }
}

fn matvec_p4_3_f32(mat: &QuantMatrix, slice: &[u8], x: &[f32], out: &mut [f32], pool: &ThreadPool, avx2_fma: bool) {
    let bpr = mat.cols / 32;
    let out_ptr_usize = out.as_mut_ptr() as usize;
    let lut = f16_lut();
    pool.parallel_for(mat.rows, &|r0, r1| {
        let out_ptr = out_ptr_usize as *mut f32;
        #[cfg(target_arch = "x86_64")]
        if avx2_fma {
            unsafe { matvec_p4_3_f32_shard_avx2(slice, bpr, r0, r1, x, out_ptr, lut) };
            return;
        }
        for r in r0..r1 {
            let row_off = r * bpr * 26;
            let mut acc = 0.0f32;
            for b in 0..bpr {
                let bo = row_off + b * 26;
                let d = lut[u16::from_le_bytes([slice[bo], slice[bo + 1]]) as usize];
                let mut sum_w = 0.0f32;
                let xb = &x[b * 32..b * 32 + 32];
                for j in 0..8 {
                    let d2 = &P4_DIGIT_LUT[slice[bo + 2 + j] as usize];
                    let d1 = &P4_DIGIT_LUT[slice[bo + 10 + j] as usize];
                    let d0 = &P4_DIGIT_LUT[slice[bo + 18 + j] as usize];
                    for lane in 0..4 {
                        sum_w += ((16 * d2[lane] + 4 * d1[lane] + d0[lane]) as f32) * xb[j * 4 + lane];
                    }
                }
                acc += d * sum_w;
            }
            unsafe { *out_ptr.add(r) = acc };
        }
    });
}

fn matvec_dispatch(
    mat: &QuantMatrix,
    raw: &[u8],
    x: &[f32],
    x_d: &mut Vec<f32>,
    x_q: &mut Vec<[i8; 32]>,
    out: &mut [f32],
    pool: &ThreadPool,
    avx2_fma: bool,
    mode: ExecMode,
    abft_override: Option<bool>,
    stats: &mut ForwardStats,
) {
    let slice = mat.raw(raw);
    match mode {
        ExecMode::Q8Avx2F32 if mat.fmt == WeightFormat::Q80 => {
            matvec_q8_f32(mat, slice, x, out, pool, avx2_fma);
        }
        ExecMode::Base4F32 if mat.fmt == WeightFormat::P43 => {
            matvec_p4_3_f32(mat, slice, x, out, pool, avx2_fma);
        }
        _ => {
            quantize_act_q8(x, x_d, x_q);
            let abft = abft_override.unwrap_or(matches!(mode, ExecMode::Q8W8A8FusedAbft | ExecMode::Base4Abft));
            let coarse = matches!(mode, ExecMode::Base4CoarseDrop);
            matvec_fused_int(mat, slice, x_d, x_q, out, pool, avx2_fma, abft, coarse, stats);
        }
    }
}

pub fn run_abft_montecarlo_faults(
    model: &Gemma3Model,
    pool: &ThreadPool,
    avx2: bool,
    trials: usize,
    seed: u64,
) -> (usize, usize, f32) {
    let raw = model.store.raw();
    let mut rng = if seed == 0 { 0xA5A5_1234_9E37_79B9 } else { seed };
    let mut xorshift = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let mut caught_healed = 0usize;
    let mut max_drift = 0.0f32;
    let mut x_d = Vec::new();
    let mut x_q = Vec::new();

    for t in 0..trials {
        let l = (xorshift() as usize) % model.cfg.n_layers;
        let which = (xorshift() as usize) % 7;
        let layer = &model.layers[l];
        let mat = match which {
            0 => &layer.w_q,
            1 => &layer.w_k,
            2 => &layer.w_v,
            3 => &layer.w_o,
            4 => &layer.w_gate,
            5 => &layer.w_up,
            _ => &layer.w_down,
        };
        let mut x = vec![0.0f32; mat.cols];
        for c in 0..mat.cols {
            // Ensure nonzero quantized activations |x_q[c]| >= 1 so every weight flip is mathematically active
            let raw_u = (((xorshift() & 0xFFFF) as f32) / 65535.0) * 0.8 + 0.2;
            let sign = if (xorshift() & 1) == 0 { 1.0 } else { -1.0 };
            x[c] = raw_u * sign;
        }
        let n_blocks = (mat.rows * mat.cols) / 32;
        let blk = (xorshift() as usize) % n_blocks;
        let fault = if t % 2 == 0 {
            InjectFaultKind::WeightBitFlip {
                block: blk,
                lane: (xorshift() as usize) % 24,
            }
        } else {
            let bit = 1u8 << ((xorshift() as usize) % 7);
            InjectFaultKind::ScaleBitFlip { block: blk, bit_mask: bit }
        };

        let mut clean_out = vec![0.0f32; mat.rows];
        let mut fault_out = vec![0.0f32; mat.rows];
        let mut st_c = ForwardStats::default();
        matvec_abft_with_healing(mat, raw, InjectFaultKind::None, &x, &mut x_d, &mut x_q, &mut clean_out, pool, avx2, &mut st_c);
        let mut st_f = ForwardStats::default();
        matvec_abft_with_healing(mat, raw, fault, &x, &mut x_d, &mut x_q, &mut fault_out, pool, avx2, &mut st_f);
        if st_f.abft_faults_healed == 1 {
            caught_healed += 1;
        }
        for (&a, &b) in clean_out.iter().zip(fault_out.iter()) {
            max_drift = max_drift.max((a - b).abs());
        }
    }
    (trials, caught_healed, max_drift)
}

pub fn matvec_abft_with_healing(
    mat: &QuantMatrix,
    clean_raw: &[u8],
    fault: InjectFaultKind,
    x: &[f32],
    x_d: &mut Vec<f32>,
    x_q: &mut Vec<[i8; 32]>,
    out: &mut [f32],
    pool: &ThreadPool,
    avx2: bool,
    stats: &mut ForwardStats,
) {
    let clean_slice = mat.raw(clean_raw);
    quantize_act_q8(x, x_d, x_q);
    let blk_bytes = mat.blk_bytes();
    match fault {
        InjectFaultKind::None => {
            matvec_fused_int(mat, clean_slice, x_d, x_q, out, pool, avx2, true, false, stats);
        }
        InjectFaultKind::WeightBitFlip { block, lane } => {
            let mut faulty = clean_slice.to_vec();
            faulty[block * blk_bytes + 2 + lane] ^= 0x01;
            if !matvec_fused_int(mat, &faulty, x_d, x_q, out, pool, avx2, true, false, stats) {
                stats.abft_faults_healed += 1;
                assert!(matvec_fused_int(mat, clean_slice, x_d, x_q, out, pool, avx2, true, false, stats));
            }
        }
        InjectFaultKind::ScaleBitFlip { block, bit_mask } => {
            let mut faulty = clean_slice.to_vec();
            faulty[block * blk_bytes + 1] ^= bit_mask;
            if !matvec_fused_int(mat, &faulty, x_d, x_q, out, pool, avx2, true, false, stats) {
                stats.abft_faults_healed += 1;
                assert!(matvec_fused_int(mat, clean_slice, x_d, x_q, out, pool, avx2, true, false, stats));
            }
        }
    }
}

fn ffn_blockgate_sparse_avx2(
    layer: &Gemma3Layer,
    raw: &[u8],
    f_norm: &[f32],
    plan: &BlockGateLayerPlan,
    h_act: &mut Vec<f32>,
    ffn_proj: &mut [f32],
    pool: &ThreadPool,
    avx2_fma: bool,
    stats: &mut ForwardStats,
) {
    let ab = plan.active_blocks.as_slice();
    let aa = plan.active_alphas.as_slice();
    let n_active = ab.len();
    stats.total_ffn_blocks += plan.total_blocks;
    stats.skipped_ffn_blocks += plan.total_blocks - n_active;
    h_act.resize(n_active * 32, 0.0);

    let gate_slice = layer.w_gate.raw(raw);
    let up_slice = layer.w_up.raw(raw);
    let bpr_in = layer.w_gate.cols / 32;
    let h_ptr_usize = h_act.as_mut_ptr() as usize;

    pool.parallel_for(n_active, &|s0, s1| {
        let h_ptr = h_ptr_usize as *mut f32;
        for slot in s0..s1 {
            let blk_id = ab[slot];
            let alpha = aa[slot];
            let row_base = blk_id * 32;
            for lane in 0..32 {
                let row_off = (row_base + lane) * bpr_in * 34;
                let mut acc_g = 0.0f32;
                let mut acc_u = 0.0f32;
                for b in 0..bpr_in {
                    let bo = row_off + b * 34;
                    let xb = &f_norm[b * 32..b * 32 + 32];
                    acc_g += dot_q8_f32_block32(&gate_slice[bo..bo + 34], xb, avx2_fma);
                    acc_u += dot_q8_f32_block32(&up_slice[bo..bo + 34], xb, avx2_fma);
                }
                unsafe { *h_ptr.add(slot * 32 + lane) = gelu_tanh(acc_g) * acc_u * alpha };
            }
        }
    });

    let down_slice = layer.w_down.raw(raw);
    let bpr_down = layer.w_down.cols / 32;
    let h_ref = h_act.as_slice();
    let out_ptr_usize = ffn_proj.as_mut_ptr() as usize;
    pool.parallel_for(layer.w_down.rows, &|r0, r1| {
        let out_ptr = out_ptr_usize as *mut f32;
        for r in r0..r1 {
            let row_off = r * bpr_down * 34;
            let mut acc = 0.0f32;
            for (slot, &blk_id) in ab.iter().enumerate() {
                let bo = row_off + blk_id * 34;
                acc += dot_q8_f32_block32(&down_slice[bo..bo + 34], &h_ref[slot * 32..slot * 32 + 32], avx2_fma);
            }
            unsafe { *out_ptr.add(r) = acc };
        }
    });
}

// Decode section profiler: nanoseconds accumulate in
// atomics when ELECTRON_PROFILE is set; report-and-reset per request.
static PROF_EMBED: AtomicU64 = AtomicU64::new(0);
static PROF_QKV: AtomicU64 = AtomicU64::new(0);
static PROF_ATTN: AtomicU64 = AtomicU64::new(0);
static PROF_OPROJ: AtomicU64 = AtomicU64::new(0);
static PROF_FFN: AtomicU64 = AtomicU64::new(0);
static PROF_LOGITS: AtomicU64 = AtomicU64::new(0);

fn prof_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ELECTRON_PROFILE").is_ok())
}

/// Decode shard variant selector (electron 9w A/B): 2 = 2-row,
/// 3 = 4-row+prefetch, anything else = proven 4-row shard.
fn repack_decode_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ELECTRON_REPACK_DECODE").map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")).unwrap_or(false))
}

fn decode_shard_kind() -> u8 {
    static KIND: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *KIND.get_or_init(|| match std::env::var("ELECTRON_DECODE_SHARD").as_deref() {
        Ok("2") => 2,
        Ok("4") => 4,
        Ok("4pf") => 3,
        Ok("sa") => 5,
        Ok("down8") => 6,
        Ok("down2") => 7,
        Ok("f64") => 8,
        Ok("rg") => 9,
        Ok("g8") => 10,
        Ok("hf") => 11,
        Ok("lmhf") => 12,
        _ => 13,
    })
}

pub(crate) fn matvec_quant(
    mat: &QuantMatrix,
    raw: &[u8],
    x: &[f32],
    x_d: &mut Vec<f32>,
    x_q: &mut Vec<[i8; 32]>,
    out: &mut [f32],
    pool: &ThreadPool,
    avx2_fma: bool,
    is_head: bool,
) {
    let mut sum32 = Vec::new();
    let mut sum16 = Vec::new();
    let mut bs8 = Vec::new();
    if mat.fmt == WeightFormat::Q80 {
        quantize_act_q8(x, x_d, x_q);
    } else {
        quantize_act_q8_with_sums(x, x_d, x_q, &mut sum32, &mut sum16);
        if mat.fmt == WeightFormat::Q40 {
            bs8.extend(sum32.iter().enumerate().map(|(b, &s)| 8.0 * x_d[b] * (s as f32)));
        }
    }
    let slice = mat.raw(raw);
    let fmt = mat.fmt;
    let cols = mat.cols;
    let out_ptr_usize = out.as_mut_ptr() as usize;
    let lut = f16_lut();
    let kind = decode_shard_kind();
    let xd_ref = &*x_d;
    let xq_ref = &*x_q;
    let sum32_ref = &sum32;
    let sum16_ref = &sum16;
    let bs8_ref = &bs8;
    pool.parallel_for(mat.rows, &|r0, r1| {
        let out_ptr = out_ptr_usize as *mut f32;
        unsafe {
            matvec_quant_rows(
                fmt, slice, cols, r0, r1, xd_ref, xq_ref, sum32_ref, sum16_ref, bs8_ref, out_ptr, lut, avx2_fma,
                kind, is_head,
            );
        }
    });
}

pub(crate) fn matvec_q8_multi_raw(
    mats: &[(&QuantMatrix, *mut f32)],
    raw: &[u8],
    x: &[f32],
    x_d: &mut Vec<f32>,
    x_q: &mut Vec<[i8; 32]>,
    pool: &ThreadPool,
    avx2_fma: bool,
) {
    let any_non_q8 = mats.iter().any(|(m, _)| m.fmt != WeightFormat::Q80);
    let mut sum32 = Vec::new();
    let mut sum16 = Vec::new();
    let mut bs8 = Vec::new();
    if any_non_q8 {
        quantize_act_q8_with_sums(x, x_d, x_q, &mut sum32, &mut sum16);
        if mats.iter().any(|(m, _)| m.fmt == WeightFormat::Q40) {
            bs8.extend(sum32.iter().enumerate().map(|(b, &s)| 8.0 * x_d[b] * (s as f32)));
        }
    } else {
        quantize_act_q8(x, x_d, x_q);
    }
    let total_rows: usize = mats.iter().map(|(m, _)| m.rows).sum();
    let lut = f16_lut();
    let kind = decode_shard_kind();
    let mut off = 0usize;
    let tasks: Vec<(WeightFormat, &[u8], usize, usize, usize, usize)> = mats
        .iter()
        .map(|(m, p)| {
            let start = off;
            off += m.rows;
            (m.fmt, m.raw(raw), m.rows, m.cols, start, *p as usize)
        })
        .collect();
    let tasks_ref = &tasks;
    let xd_ref = &*x_d;
    let xq_ref = &*x_q;
    let sum32_ref = &sum32;
    let sum16_ref = &sum16;
    let bs8_ref = &bs8;
    pool.parallel_for(total_rows, &|r0, r1| {
        for &(fmt, slice, rows, cols, start, out_usize) in tasks_ref {
            let end = start + rows;
            let s0 = r0.max(start);
            let s1 = r1.min(end);
            if s0 >= s1 {
                continue;
            }
            let lr0 = s0 - start;
            let lr1 = s1 - start;
            let out_ptr = out_usize as *mut f32;
            unsafe {
                matvec_quant_rows(
                    fmt, slice, cols, lr0, lr1, xd_ref, xq_ref, sum32_ref, sum16_ref, bs8_ref, out_ptr, lut,
                    avx2_fma, kind, false,
                );
            }
        }
    });
}

#[inline]
fn prof_tick(c: &AtomicU64, start: std::time::Instant) {
    c.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

pub fn decode_profile_report() -> String {
    let take = |c: &AtomicU64| c.swap(0, Ordering::Relaxed) as f64 / 1e9;
    let (e, q, a, o, f, l) = (
        take(&PROF_EMBED),
        take(&PROF_QKV),
        take(&PROF_ATTN),
        take(&PROF_OPROJ),
        take(&PROF_FFN),
        take(&PROF_LOGITS),
    );
    let tot = e + q + a + o + f + l;
    let prune_c = PRUNE_COMPUTED.swap(0, Ordering::Relaxed);
    let prune_s = PRUNE_SKIPPED.swap(0, Ordering::Relaxed);
    let pct = |v: f64| if tot > 0.0 { v / tot * 100.0 } else { 0.0 };
    format!(
        "[electron-decode-profile] total={tot:.3}s embed={e:.3}s({:.1}%) qkv={q:.3}s({:.1}%) attn={a:.3}s({:.1}%) oproj={o:.3}s({:.1}%) ffn={f:.3}s({:.1}%) logits={l:.3}s({:.1}%) prune_computed={prune_c} prune_skipped={prune_s}",
        pct(e), pct(q), pct(a), pct(o), pct(f), pct(l)
    )
}

pub fn forward_token_fast(
    model: &Gemma3Model,
    kv: &mut KvCache,
    sb: &mut ScratchBuffers,
    pool: &ThreadPool,
    avx2_fma: bool,
    token_id: usize,
    pos: usize,
    mode: ExecMode,
    blockgate_plan: Option<&[BlockGateLayerPlan]>,
    layer9_down_fault: InjectFaultKind,
    compute_logits: bool,
) -> ForwardStats {
    let cfg = &model.cfg;
    let raw = model.store.raw();
    let mut stats = ForwardStats::default();

    let prof_on = prof_enabled();
    let mut tmark = std::time::Instant::now();
    dequant_row(&model.token_embd, raw, token_id, &mut sb.x);
    let emb_scale = (cfg.n_embd as f32).sqrt();
    for v in &mut sb.x {
        *v *= emb_scale;
    }
    if prof_on {
        prof_tick(&PROF_EMBED, tmark);
        tmark = std::time::Instant::now();
    }

    let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
    let n_kv_groups = cfg.n_head / cfg.n_kv_head;

    for (l, layer) in model.layers.iter().enumerate() {
        rmsnorm(&sb.x, &layer.attn_norm, cfg.norm_eps, &mut sb.x_norm);
        if matches!(mode, ExecMode::Q8W8A8Raw)
            && !repack_decode_enabled()
            && !matches!(layer.w_q.fmt, WeightFormat::P42 | WeightFormat::P43)
            && !matches!(layer.w_k.fmt, WeightFormat::P42 | WeightFormat::P43)
            && !matches!(layer.w_v.fmt, WeightFormat::P42 | WeightFormat::P43)
            && matches!(decode_shard_kind(), 4 | 9 | 10 | 11 | 12 | 13)
        {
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
        } else {
            matvec_dispatch(&layer.w_q, raw, &sb.x_norm, &mut sb.x_d, &mut sb.x_q, &mut sb.q, pool, avx2_fma, mode, None, &mut stats);
            matvec_dispatch(&layer.w_k, raw, &sb.x_norm, &mut sb.x_d, &mut sb.x_q, &mut sb.k, pool, avx2_fma, mode, None, &mut stats);
            matvec_dispatch(&layer.w_v, raw, &sb.x_norm, &mut sb.x_d, &mut sb.x_q, &mut sb.v, pool, avx2_fma, mode, None, &mut stats);
        }
        if prof_on {
            prof_tick(&PROF_QKV, tmark);
            tmark = std::time::Instant::now();
        }

        for h in 0..cfg.n_head {
            let s = h * cfg.head_dim;
            rmsnorm(&sb.q[s..s + cfg.head_dim], &layer.attn_q_norm, cfg.norm_eps, &mut sb.norm_head);
            sb.q[s..s + cfg.head_dim].copy_from_slice(&sb.norm_head);
        }
        for h in 0..cfg.n_kv_head {
            let s = h * cfg.head_dim;
            rmsnorm(&sb.k[s..s + cfg.head_dim], &layer.attn_k_norm, cfg.norm_eps, &mut sb.norm_head);
            sb.k[s..s + cfg.head_dim].copy_from_slice(&sb.norm_head);
        }

        let is_global = (l + 1) % 6 == 0;
        if is_global {
            apply_rope_table(&mut sb.q, cfg.head_dim, pos, &model.rope_global_cos, &model.rope_global_sin);
            apply_rope_table(&mut sb.k, cfg.head_dim, pos, &model.rope_global_cos, &model.rope_global_sin);
        } else {
            apply_rope_table(&mut sb.q, cfg.head_dim, pos, &model.rope_local_cos, &model.rope_local_sin);
            apply_rope_table(&mut sb.k, cfg.head_dim, pos, &model.rope_local_cos, &model.rope_local_sin);
        }

        kv.store(l, pos, &sb.k, &sb.v);

        let start_pos = if !is_global && pos + 1 > cfg.sliding_window {
            pos + 1 - cfg.sliding_window
        } else {
            0
        };
        let n_past = pos - start_pos + 1;
        let scores = &mut sb.scores[..n_past];

        for h in 0..cfg.n_head {
            let kv_h = h / n_kv_groups;
            let kv_head_off = kv_h * cfg.head_dim;
            let qh = &sb.q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for (idx, p) in (start_pos..=pos).enumerate() {
                let dot = kv.dot_k(l, p, kv_head_off, cfg.head_dim, qh, avx2_fma);
                let sc = dot * attn_scale;
                scores[idx] = sc;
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
            for (idx, p) in (start_pos..=pos).enumerate() {
                kv.accum_v(l, p, kv_head_off, cfg.head_dim, scores[idx] * inv_sum, out_h);
            }
        }

        if prof_on {
            prof_tick(&PROF_ATTN, tmark);
            tmark = std::time::Instant::now();
        }
        matvec_dispatch(&layer.w_o, raw, &sb.ctx, &mut sb.x_d, &mut sb.x_q, &mut sb.attn_proj, pool, avx2_fma, mode, None, &mut stats);
        rmsnorm(&sb.attn_proj, &layer.post_attn_norm, cfg.norm_eps, &mut sb.post_buf);
        for i in 0..cfg.n_embd {
            sb.x[i] += sb.post_buf[i];
        }
        if prof_on {
            prof_tick(&PROF_OPROJ, tmark);
            tmark = std::time::Instant::now();
        }

        rmsnorm(&sb.x, &layer.ffn_norm, cfg.norm_eps, &mut sb.f_norm);
        if mode == ExecMode::BlockGateSparseAvx2 {
            if let Some(plans) = blockgate_plan {
                ffn_blockgate_sparse_avx2(layer, raw, &sb.f_norm, &plans[l], &mut sb.h_act, &mut sb.ffn_proj, pool, avx2_fma, &mut stats);
            } else {
                matvec_dispatch(&layer.w_gate, raw, &sb.f_norm, &mut sb.x_d, &mut sb.x_q, &mut sb.gate, pool, avx2_fma, ExecMode::Q8Avx2F32, None, &mut stats);
                matvec_dispatch(&layer.w_up, raw, &sb.f_norm, &mut sb.x_d, &mut sb.x_q, &mut sb.up, pool, avx2_fma, ExecMode::Q8Avx2F32, None, &mut stats);
                for i in 0..cfg.n_ff {
                    sb.gate[i] = gelu_tanh(sb.gate[i]) * sb.up[i];
                }
                matvec_dispatch(&layer.w_down, raw, &sb.gate, &mut sb.x_d, &mut sb.x_q, &mut sb.ffn_proj, pool, avx2_fma, ExecMode::Q8Avx2F32, None, &mut stats);
            }
        } else {
            if matches!(mode, ExecMode::Q8W8A8Raw)
                && !repack_decode_enabled()
                && !matches!(layer.w_gate.fmt, WeightFormat::P42 | WeightFormat::P43)
                && !matches!(layer.w_up.fmt, WeightFormat::P42 | WeightFormat::P43)
                && matches!(decode_shard_kind(), 4 | 9 | 10 | 11 | 12 | 13)
            {
                matvec_q8_multi_raw(
                    &[
                        (&layer.w_gate, sb.gate.as_mut_ptr()),
                        (&layer.w_up, sb.up.as_mut_ptr()),
                    ],
                    raw,
                    &sb.f_norm,
                    &mut sb.x_d,
                    &mut sb.x_q,
                    pool,
                    avx2_fma,
                );
            } else {
                matvec_dispatch(&layer.w_gate, raw, &sb.f_norm, &mut sb.x_d, &mut sb.x_q, &mut sb.gate, pool, avx2_fma, mode, None, &mut stats);
                matvec_dispatch(&layer.w_up, raw, &sb.f_norm, &mut sb.x_d, &mut sb.x_q, &mut sb.up, pool, avx2_fma, mode, None, &mut stats);
            }
            for i in 0..cfg.n_ff {
                sb.gate[i] = gelu_tanh(sb.gate[i]) * sb.up[i];
            }
            if l == 9 && !matches!(layer9_down_fault, InjectFaultKind::None) {
                matvec_abft_with_healing(&layer.w_down, raw, layer9_down_fault, &sb.gate, &mut sb.x_d, &mut sb.x_q, &mut sb.ffn_proj, pool, avx2_fma, &mut stats);
            } else {
                matvec_dispatch(&layer.w_down, raw, &sb.gate, &mut sb.x_d, &mut sb.x_q, &mut sb.ffn_proj, pool, avx2_fma, mode, None, &mut stats);
            }
        }

        rmsnorm(&sb.ffn_proj, &layer.post_ffw_norm, cfg.norm_eps, &mut sb.post_buf);
        for i in 0..cfg.n_embd {
            sb.x[i] += sb.post_buf[i];
        }
        if prof_on {
            prof_tick(&PROF_FFN, tmark);
            tmark = std::time::Instant::now();
        }
    }

    if compute_logits {
        rmsnorm(&sb.x, &model.output_norm, cfg.norm_eps, &mut sb.x_final);
        compute_lm_head(model, raw, &sb.x_final, &mut sb.x_d, &mut sb.x_q, &mut sb.logits, pool, avx2_fma, mode);
        if prof_on {
            prof_tick(&PROF_LOGITS, tmark);
        }
    }
    stats
}

fn compute_lm_head(
    model: &Gemma3Model,
    raw: &[u8],
    x_final: &[f32],
    x_d: &mut Vec<f32>,
    x_q: &mut Vec<[i8; 32]>,
    logits: &mut [f32],
    pool: &ThreadPool,
    avx2_fma: bool,
    mode: ExecMode,
) {
    let mut dummy = ForwardStats::default();
    if logits_prune_enabled() && matches!(mode, ExecMode::Q8W8A8Raw) {
        if let Some(p) = &model.logits_pruner {
            p.compute_trimmed(&model.token_embd, raw, x_final, logits, avx2_fma);
        } else {
            matvec_dispatch(&model.token_embd, raw, x_final, x_d, x_q, logits, pool, avx2_fma, mode, Some(false), &mut dummy);
        }
    } else if matches!(mode, ExecMode::Q8W8A8Raw)
        && model.token_embd.fmt == WeightFormat::Q80
        && avx2_fma
        && !repack_decode_enabled()
        && matches!(decode_shard_kind(), 10 | 11 | 12 | 13)
    {
        quantize_act_q8(x_final, x_d, x_q);
        let slice = model.token_embd.raw(raw);
        let bpr = model.token_embd.cols / 32;
        let out_ptr_usize = logits.as_mut_ptr() as usize;
        let lut = f16_lut();
        let xd = &*x_d;
        let xq = &*x_q;
        let kind = decode_shard_kind();
        pool.parallel_for(model.token_embd.rows, &|r0, r1| {
            let out_ptr = out_ptr_usize as *mut f32;
            #[cfg(target_arch = "x86_64")]
            unsafe {
                if kind == 10 {
                    matvec_q8_w8a8_gemm8_fast_avx2(slice, bpr, r0, r1, xd, xq, out_ptr, lut);
                } else {
                    matvec_q8_w8a8_head_fast_avx2(slice, bpr, r0, r1, xd, xq, out_ptr, lut);
                }
            }
        });
    } else {
        matvec_dispatch(&model.token_embd, raw, x_final, x_d, x_q, logits, pool, avx2_fma, mode, Some(false), &mut dummy);
    }
}

#[derive(Default)]
pub(crate) struct BatchActBufs {
    pub xd_all: Vec<f32>,
    pub xq_all: Vec<[i8; 32]>,
    pub sum32_all: Vec<i32>,
    pub sum16_all: Vec<i32>,
    pub bs8_all: Vec<f32>,
    pub tmp_d: Vec<f32>,
    pub tmp_q: Vec<[i8; 32]>,
    pub tmp_s32: Vec<i32>,
    pub tmp_s16: Vec<i32>,
}

impl BatchActBufs {
    pub fn prepare(&mut self, xs: &[f32], cols: usize, t_count: usize, need_sums: bool) {
        let bpr = cols / 32;
        self.xd_all.clear();
        self.xq_all.clear();
        self.xd_all.reserve(t_count * bpr);
        self.xq_all.reserve(t_count * bpr);
        if need_sums {
            self.sum32_all.clear();
            self.sum16_all.clear();
            self.bs8_all.clear();
            self.sum32_all.reserve(t_count * bpr);
            self.sum16_all.reserve(t_count * bpr * 2);
            self.bs8_all.reserve(t_count * bpr);
            for t in 0..t_count {
                quantize_act_q8_with_sums(
                    &xs[t * cols..(t + 1) * cols],
                    &mut self.tmp_d,
                    &mut self.tmp_q,
                    &mut self.tmp_s32,
                    &mut self.tmp_s16,
                );
                self.xd_all.extend_from_slice(&self.tmp_d);
                self.xq_all.extend_from_slice(&self.tmp_q);
                self.sum32_all.extend_from_slice(&self.tmp_s32);
                self.sum16_all.extend_from_slice(&self.tmp_s16);
                for (b, &s) in self.tmp_s32.iter().enumerate() {
                    self.bs8_all.push(8.0 * self.tmp_d[b] * (s as f32));
                }
            }
        } else {
            for t in 0..t_count {
                quantize_act_q8(&xs[t * cols..(t + 1) * cols], &mut self.tmp_d, &mut self.tmp_q);
                self.xd_all.extend_from_slice(&self.tmp_d);
                self.xq_all.extend_from_slice(&self.tmp_q);
            }
        }
    }
}

pub(crate) fn matmat_quant_multi_batched(
    mats: &[(&QuantMatrix, &mut [f32])],
    raw: &[u8],
    xs: &[f32],
    cols: usize,
    t_count: usize,
    pool: &ThreadPool,
    avx2_fma: bool,
    bufs: &mut BatchActBufs,
) {
    if t_count == 0 || mats.is_empty() {
        return;
    }
    let need_sums = mats.iter().any(|(m, _)| !matches!(m.fmt, WeightFormat::Q80 | WeightFormat::P42 | WeightFormat::P43));
    bufs.prepare(xs, cols, t_count, need_sums);
    let bpr = cols / 32;
    let lut = f16_lut();
    let kind = decode_shard_kind();
    let tile_sz: usize = std::env::var("ELECTRON_TILE").ok().and_then(|v| v.parse().ok()).unwrap_or(64).max(16);

    let mut total_tiles = 0usize;
    let mut tasks: Vec<(WeightFormat, &[u8], usize, usize, usize, usize, usize)> = Vec::with_capacity(mats.len());
    for (m, out) in mats {
        let n_tiles = m.rows.div_ceil(tile_sz);
        let t_start = total_tiles;
        total_tiles += n_tiles;
        tasks.push((m.fmt, m.raw(raw), m.rows, m.cols, t_start, n_tiles, out.as_ptr() as usize));
    }
    let tasks_ref = &tasks;
    let xd_all = &bufs.xd_all;
    let xq_all = &bufs.xq_all;
    let sum32_all = &bufs.sum32_all;
    let sum16_all = &bufs.sum16_all;
    let bs8_all = &bufs.bs8_all;

    pool.parallel_for(total_tiles, &|g0, g1| {
        for &(fmt, slice, rows, m_cols, t_start, n_tiles, out_u) in tasks_ref {
            let t_end = t_start + n_tiles;
            let s0 = g0.max(t_start);
            let s1 = g1.min(t_end);
            if s0 >= s1 {
                continue;
            }
            let base = out_u as *mut f32;
            let r0 = (s0 - t_start) * tile_sz;
            let r1 = ((s1 - t_start) * tile_sz).min(rows);
            #[cfg(target_arch = "x86_64")]
            if avx2_fma && fmt == WeightFormat::Q80 && t_count >= 2 {
                unsafe { matmat_q8_w8a8_tile_avx2(slice, bpr, r0, r1, t_count, xd_all, xq_all, base, rows, lut) };
                continue;
            }
            for tile in s0..s1 {
                let tr0 = (tile - t_start) * tile_sz;
                let tr1 = (tr0 + tile_sz).min(rows);
                for t in 0..t_count {
                    let out_ptr = unsafe { base.add(t * rows) };
                    let xd = &xd_all[t * bpr..(t + 1) * bpr];
                    let xq = &xq_all[t * bpr..(t + 1) * bpr];
                    let s32 = if need_sums { &sum32_all[t * bpr..(t + 1) * bpr] } else { &[][..] };
                    let s16 = if need_sums { &sum16_all[t * bpr * 2..(t + 1) * bpr * 2] } else { &[][..] };
                    let bs8 = if need_sums { &bs8_all[t * bpr..(t + 1) * bpr] } else { &[][..] };
                    unsafe {
                        matvec_quant_rows(
                            fmt, slice, m_cols, tr0, tr1, xd, xq, s32, s16, bs8, out_ptr, lut, avx2_fma, kind, false,
                        );
                    }
                }
            }
        }
    });
}

/// Batched matmat, fused-int path: activations for `t_count` rows are
/// pre-quantized (`xd_all`/`xq_all`, token-major), then each weight block
/// is loaded once and dotted against every row. Mirrors the scalar
/// fallback accumulation order of `matvec_fused_int` per output element.
fn matmat_batched_fused(
    mat: &QuantMatrix,
    slice: &[u8],
    xd_all: &[f32],
    xq_all: &[[i8; 32]],
    sum32_all: &[i32],
    sum16_all: &[i32],
    bs8_all: &[f32],
    t_count: usize,
    out: &mut [f32],
    pool: &ThreadPool,
    avx2_fma: bool,
    regroup: bool,
) {
    let bpr = mat.cols / 32;
    let lut = f16_lut();
    let kind = decode_shard_kind();
    let out_ptr_usize = out.as_mut_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    if avx2_fma && !matches!(mat.fmt, WeightFormat::P42) {
        let tile_sz: usize = std::env::var("ELECTRON_TILE").ok().and_then(|v| v.parse().ok()).unwrap_or(64).max(16);
        let tiles = mat.rows.div_ceil(tile_sz);
        pool.parallel_for(tiles, &|t0, t1| {
            let base = out_ptr_usize as *mut f32;
            for tile in t0..t1 {
                let r0 = tile * tile_sz;
                let r1 = (r0 + tile_sz).min(mat.rows);
                if mat.fmt == WeightFormat::Q80 && regroup && t_count >= 2 {
                    unsafe { matmat_q8_w8a8_tile_avx2(slice, bpr, r0, r1, t_count, xd_all, xq_all, base, mat.rows, lut) };
                    continue;
                }
                for t in 0..t_count {
                    let out_ptr = unsafe { base.add(t * mat.rows) };
                    let xd = &xd_all[t * bpr..(t + 1) * bpr];
                    let xq = &xq_all[t * bpr..(t + 1) * bpr];
                    match mat.fmt {
                        WeightFormat::Q80 => {
                            if regroup {
                                unsafe { matvec_q8_w8a8_gemmrg_avx2(slice, bpr, r0, r1, xd, xq, out_ptr, lut) };
                            } else {
                                unsafe { gemm_q8_w8a8_shard_avx2(slice, bpr, r0, r1, xd, xq, out_ptr, lut) };
                            }
                        }
                        WeightFormat::P43 => {
                            let _ = unsafe { matvec_p4_3_shard_avx2(slice, bpr, r0, r1, xd, xq, out_ptr, lut, false, false) };
                        }
                        WeightFormat::Q40 | WeightFormat::Q50 | WeightFormat::Q4K | WeightFormat::Q6K => {
                            let s32 = &sum32_all[t * bpr..(t + 1) * bpr];
                            let s16 = &sum16_all[t * bpr * 2..(t + 1) * bpr * 2];
                            let bs8 = &bs8_all[t * bpr..(t + 1) * bpr];
                            unsafe {
                                matvec_quant_rows(
                                    mat.fmt, slice, mat.cols, r0, r1, xd, xq, s32, s16, bs8, out_ptr, lut, avx2_fma,
                                    kind, false,
                                );
                            }
                        }
                        WeightFormat::P42 => {}
                    }
                }
            }
        });
        return;
    }
    pool.parallel_for(mat.rows, &|r0, r1| {
        let out_ptr = out_ptr_usize as *mut f32;
        if matches!(mat.fmt, WeightFormat::Q40 | WeightFormat::Q50 | WeightFormat::Q4K | WeightFormat::Q6K) {
            for t in 0..t_count {
                let xd = &xd_all[t * bpr..(t + 1) * bpr];
                let xq = &xq_all[t * bpr..(t + 1) * bpr];
                let s32 = &sum32_all[t * bpr..(t + 1) * bpr];
                let s16 = &sum16_all[t * bpr * 2..(t + 1) * bpr * 2];
                let bs8 = &bs8_all[t * bpr..(t + 1) * bpr];
                unsafe {
                    matvec_quant_rows(
                        mat.fmt,
                        slice,
                        mat.cols,
                        r0,
                        r1,
                        xd,
                        xq,
                        s32,
                        s16,
                        bs8,
                        out_ptr.add(t * mat.rows),
                        lut,
                        avx2_fma,
                        kind,
                        false,
                    );
                }
            }
            return;
        }
        let mut acc = vec![0.0f32; t_count];
        match mat.fmt {
            WeightFormat::Q80 => {
                for r in r0..r1 {
                    acc.fill(0.0);
                    let row_off = r * bpr * 34;
                    for b in 0..bpr {
                        let bo = row_off + b * 34;
                        let d = lut[u16::from_le_bytes([slice[bo], slice[bo + 1]]) as usize];
                        let w_ptr = slice[bo + 2..bo + 34].as_ptr() as *const i8;
                        for t in 0..t_count {
                            let bd = dot_i8_block32(w_ptr, xq_all[t * bpr + b].as_ptr(), avx2_fma);
                            acc[t] += (d * xd_all[t * bpr + b]) * (bd as f32);
                        }
                    }
                    for t in 0..t_count {
                        unsafe { *out_ptr.add(t * mat.rows + r) = acc[t] };
                    }
                }
            }
            WeightFormat::P43 => {
                for r in r0..r1 {
                    acc.fill(0.0);
                    let row_off = r * bpr * 26;
                    for b in 0..bpr {
                        let bo = row_off + b * 26;
                        let d = lut[u16::from_le_bytes([slice[bo], slice[bo + 1]]) as usize];
                        for t in 0..t_count {
                            let bd = dot_p4_3_q8_block32(&slice[bo..bo + 26], &xq_all[t * bpr + b], false, avx2_fma);
                            acc[t] += (d * xd_all[t * bpr + b]) * (bd as f32);
                        }
                    }
                    for t in 0..t_count {
                        unsafe { *out_ptr.add(t * mat.rows + r) = acc[t] };
                    }
                }
            }
            WeightFormat::P42 => {
                for r in r0..r1 {
                    acc.fill(0.0);
                    let row_off = r * bpr * 18;
                    for b in 0..bpr {
                        let bo = row_off + b * 18;
                        let d = lut[u16::from_le_bytes([slice[bo], slice[bo + 1]]) as usize];
                        for t in 0..t_count {
                            let bd = dot_p4_2_q8_block32(&slice[bo..bo + 18], &xq_all[t * bpr + b], false, avx2_fma);
                            acc[t] += (d * xd_all[t * bpr + b]) * (bd as f32);
                        }
                    }
                    for t in 0..t_count {
                        unsafe { *out_ptr.add(t * mat.rows + r) = acc[t] };
                    }
                }
            }
            WeightFormat::Q40 | WeightFormat::Q50 | WeightFormat::Q4K | WeightFormat::Q6K => unreachable!(),
        }
    });
}

/// Batched matmat, Q8_0 x f32 path (mirrors `matvec_q8_f32` fallback).
fn matmat_batched_q80_f32(
    mat: &QuantMatrix,
    slice: &[u8],
    xs: &[f32],
    t_count: usize,
    out: &mut [f32],
    pool: &ThreadPool,
    avx2_fma: bool,
) {
    let bpr = mat.cols / 32;
    let out_ptr_usize = out.as_mut_ptr() as usize;
    // AVX2 row-tile path over the proven f32 shard kernel (see fused path).
    #[cfg(target_arch = "x86_64")]
    if avx2_fma {
        let tile_sz: usize = std::env::var("ELECTRON_TILE").ok().and_then(|v| v.parse().ok()).unwrap_or(64).max(16);
        let tiles = mat.rows.div_ceil(tile_sz);
        let lut = f16_lut();
        pool.parallel_for(tiles, &|t0, t1| {
            let base = out_ptr_usize as *mut f32;
            for tile in t0..t1 {
                let r0 = tile * tile_sz;
                let r1 = (r0 + tile_sz).min(mat.rows);
                for t in 0..t_count {
                    let out_ptr = unsafe { base.add(t * mat.rows) };
                    unsafe { matvec_q8_f32_shard_avx2(slice, bpr, r0, r1, &xs[t * mat.cols..(t + 1) * mat.cols], out_ptr, lut) };
                }
            }
        });
        return;
    }
    pool.parallel_for(mat.rows, &|r0, r1| {
        let out_ptr = out_ptr_usize as *mut f32;
        let mut acc = vec![0.0f32; t_count];
        for r in r0..r1 {
            acc.fill(0.0);
            let row_off = r * bpr * 34;
            for b in 0..bpr {
                let bo = row_off + b * 34;
                let blk = &slice[bo..bo + 34];
                for t in 0..t_count {
                    let base = t * mat.cols + b * 32;
                    acc[t] += dot_q8_f32_block32(blk, &xs[base..base + 32], avx2_fma);
                }
            }
            for t in 0..t_count {
                unsafe { *out_ptr.add(t * mat.rows + r) = acc[t] };
            }
        }
    });
}

fn matmat_batched_dispatch(
    mat: &QuantMatrix,
    raw: &[u8],
    xs: &[f32],
    t_count: usize,
    out: &mut [f32],
    pool: &ThreadPool,
    avx2_fma: bool,
    mode: ExecMode,
    bufs: &mut BatchActBufs,
    regroup: bool,
) {
    let slice = mat.raw(raw);
    match mode {
        ExecMode::Q8Avx2F32 if mat.fmt == WeightFormat::Q80 => {
            matmat_batched_q80_f32(mat, slice, xs, t_count, out, pool, avx2_fma);
        }
        _ => {
            let need_sums = !matches!(mat.fmt, WeightFormat::Q80 | WeightFormat::P42 | WeightFormat::P43);
            bufs.prepare(xs, mat.cols, t_count, need_sums);
            matmat_batched_fused(
                mat,
                slice,
                &bufs.xd_all,
                &bufs.xq_all,
                &bufs.sum32_all,
                &bufs.sum16_all,
                &bufs.bs8_all,
                t_count,
                out,
                pool,
                avx2_fma,
                regroup,
            );
        }
    }
}

/// Batched prefill: same math as `forward_token_fast`, but each linear
/// projection streams its weight matrix once per chunk of prompt tokens
/// instead of once per token. Attention stays per-position because it
/// writes and reads the KV cache sequentially. The ABFT audit is not run
/// on this path (it only detects faults; clean-path numerics match the
/// token loop, and decode still audits when enabled). BlockGate sparse
/// mode falls back to dense FFN, mirroring the token path without a plan.
pub fn forward_prompt_batched(
    model: &Gemma3Model,
    kv: &mut KvCache,
    sb: &mut ScratchBuffers,
    pool: &ThreadPool,
    avx2_fma: bool,
    token_ids: &[usize],
    start_pos: usize,
    mode: ExecMode,
    compute_logits_last: bool,
    regroup: bool,
) -> ForwardStats {
    const CHUNK: usize = 256;
    let cfg = &model.cfg;
    let raw = model.store.raw();
    let stats = ForwardStats::default();
    if token_ids.is_empty() {
        return stats;
    }
    let emb_scale = (cfg.n_embd as f32).sqrt();
    let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
    let n_kv_groups = cfg.n_head / cfg.n_kv_head;
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_kv_head * cfg.head_dim;
    let d = cfg.n_embd;
    let ffn_mode = if std::env::var("ELECTRON_FFN_F32").is_ok() {
        ExecMode::Q8Avx2F32
    } else if mode == ExecMode::BlockGateSparseAvx2 {
        ExecMode::Q8Avx2F32
    } else {
        mode
    };

    let mut x = vec![0.0f32; CHUNK * d];
    let mut xn = vec![0.0f32; CHUNK * d];
    let mut qm = vec![0.0f32; CHUNK * q_dim];
    let mut km = vec![0.0f32; CHUNK * kv_dim];
    let mut vm = vec![0.0f32; CHUNK * kv_dim];
    let mut ctx = vec![0.0f32; CHUNK * q_dim];
    let mut aproj = vec![0.0f32; CHUNK * d];
    let mut post = vec![0.0f32; CHUNK * d];
    let mut fnorm = vec![0.0f32; CHUNK * d];
    let mut gate = vec![0.0f32; CHUNK * cfg.n_ff];
    let mut up = vec![0.0f32; CHUNK * cfg.n_ff];
    let mut fproj = vec![0.0f32; CHUNK * d];
    let mut act_bufs = BatchActBufs::default();
    let prof = std::env::var("ELECTRON_PROFILE").is_ok();
    let mut t_embed = 0.0f64;
    let mut t_qkv = 0.0f64;
    let mut t_attn = 0.0f64;
    let mut t_oproj = 0.0f64;
    let mut t_ffn = 0.0f64;
    let mut t_ffn_gate = 0.0f64;
    let mut t_ffn_up = 0.0f64;
    let mut t_ffn_down = 0.0f64;
    let t_wall = std::time::Instant::now();

    let mut chunk_start = 0usize;
    while chunk_start < token_ids.len() {
        let t_count = (token_ids.len() - chunk_start).min(CHUNK);
        let toks = &token_ids[chunk_start..chunk_start + t_count];
        let sec_embed = std::time::Instant::now();
        for (t, &tok) in toks.iter().enumerate() {
            dequant_row(&model.token_embd, raw, tok, &mut x[t * d..(t + 1) * d]);
            for v in &mut x[t * d..(t + 1) * d] {
                *v *= emb_scale;
            }
        }
        if prof {
            t_embed += sec_embed.elapsed().as_secs_f64();
        }

        for (l, layer) in model.layers.iter().enumerate() {
            let sec_qkv = std::time::Instant::now();
            for t in 0..t_count {
                rmsnorm(&x[t * d..(t + 1) * d], &layer.attn_norm, cfg.norm_eps, &mut xn[t * d..(t + 1) * d]);
            }
            let xn_view = &xn[..t_count * d];
            matmat_batched_dispatch(&layer.w_q, raw, xn_view, t_count, &mut qm[..t_count * q_dim], pool, avx2_fma, mode, &mut act_bufs, regroup);
            matmat_batched_dispatch(&layer.w_k, raw, xn_view, t_count, &mut km[..t_count * kv_dim], pool, avx2_fma, mode, &mut act_bufs, regroup);
            matmat_batched_dispatch(&layer.w_v, raw, xn_view, t_count, &mut vm[..t_count * kv_dim], pool, avx2_fma, mode, &mut act_bufs, regroup);
            if prof {
                t_qkv += sec_qkv.elapsed().as_secs_f64();
            }
            let sec_attn = std::time::Instant::now();
            let is_global = (l + 1) % 6 == 0;
            for t in 0..t_count {
                let pos = start_pos + chunk_start + t;
                for h in 0..cfg.n_head {
                    let s = t * q_dim + h * cfg.head_dim;
                    rmsnorm(&qm[s..s + cfg.head_dim], &layer.attn_q_norm, cfg.norm_eps, &mut sb.norm_head);
                    qm[s..s + cfg.head_dim].copy_from_slice(&sb.norm_head);
                }
                for h in 0..cfg.n_kv_head {
                    let s = t * kv_dim + h * cfg.head_dim;
                    rmsnorm(&km[s..s + cfg.head_dim], &layer.attn_k_norm, cfg.norm_eps, &mut sb.norm_head);
                    km[s..s + cfg.head_dim].copy_from_slice(&sb.norm_head);
                }
                if is_global {
                    apply_rope_table(&mut qm[t * q_dim..(t + 1) * q_dim], cfg.head_dim, pos, &model.rope_global_cos, &model.rope_global_sin);
                    apply_rope_table(&mut km[t * kv_dim..(t + 1) * kv_dim], cfg.head_dim, pos, &model.rope_global_cos, &model.rope_global_sin);
                } else {
                    apply_rope_table(&mut qm[t * q_dim..(t + 1) * q_dim], cfg.head_dim, pos, &model.rope_local_cos, &model.rope_local_sin);
                    apply_rope_table(&mut km[t * kv_dim..(t + 1) * kv_dim], cfg.head_dim, pos, &model.rope_local_cos, &model.rope_local_sin);
                }
                kv.store(l, pos, &km[t * kv_dim..(t + 1) * kv_dim], &vm[t * kv_dim..(t + 1) * kv_dim]);

                let start_p = if !is_global && pos + 1 > cfg.sliding_window {
                    pos + 1 - cfg.sliding_window
                } else {
                    0
                };
                let n_past = pos - start_p + 1;
                for h in 0..cfg.n_head {
                    let kv_h = h / n_kv_groups;
                    let kv_head_off = kv_h * cfg.head_dim;
                    let qh = &qm[t * q_dim + h * cfg.head_dim..t * q_dim + (h + 1) * cfg.head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for (idx, p) in (start_p..=pos).enumerate() {
                        let dot = kv.dot_k(l, p, kv_head_off, cfg.head_dim, &qh, avx2_fma);
                        let sc = dot * attn_scale;
                        sb.scores[idx] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for sc in sb.scores[..n_past].iter_mut() {
                        *sc = (*sc - max_s).exp();
                        sum_e += *sc;
                    }
                    let inv_sum = 1.0 / sum_e;
                    let ctx_off = t * q_dim + h * cfg.head_dim;
                    ctx[ctx_off..ctx_off + cfg.head_dim].fill(0.0);
                    for (idx, p) in (start_p..=pos).enumerate() {
                        let w = sb.scores[idx] * inv_sum;
                        kv.accum_v(l, p, kv_head_off, cfg.head_dim, w, &mut ctx[ctx_off..ctx_off + cfg.head_dim]);
                    }
                }
            }

            if prof {
                t_attn += sec_attn.elapsed().as_secs_f64();
            }
            let sec_o = std::time::Instant::now();
            matmat_batched_dispatch(&layer.w_o, raw, &ctx[..t_count * q_dim], t_count, &mut aproj[..t_count * d], pool, avx2_fma, mode, &mut act_bufs, regroup);
            for t in 0..t_count {
                rmsnorm(&aproj[t * d..(t + 1) * d], &layer.post_attn_norm, cfg.norm_eps, &mut post[t * d..(t + 1) * d]);
                for i in 0..d {
                    x[t * d + i] += post[t * d + i];
                }
            }
            if prof {
                t_oproj += sec_o.elapsed().as_secs_f64();
            }
            let sec_ffn = std::time::Instant::now();

            for t in 0..t_count {
                rmsnorm(&x[t * d..(t + 1) * d], &layer.ffn_norm, cfg.norm_eps, &mut fnorm[t * d..(t + 1) * d]);
            }
            let fn_view = &fnorm[..t_count * d];
            let sec_gate = std::time::Instant::now();
            matmat_batched_dispatch(&layer.w_gate, raw, fn_view, t_count, &mut gate[..t_count * cfg.n_ff], pool, avx2_fma, ffn_mode, &mut act_bufs, regroup);
            if prof {
                t_ffn_gate += sec_gate.elapsed().as_secs_f64();
            }
            let sec_up = std::time::Instant::now();
            matmat_batched_dispatch(&layer.w_up, raw, fn_view, t_count, &mut up[..t_count * cfg.n_ff], pool, avx2_fma, ffn_mode, &mut act_bufs, regroup);
            if prof {
                t_ffn_up += sec_up.elapsed().as_secs_f64();
            }
            for idx in 0..t_count * cfg.n_ff {
                gate[idx] = gelu_tanh(gate[idx]) * up[idx];
            }
            let sec_down = std::time::Instant::now();
            matmat_batched_dispatch(&layer.w_down, raw, &gate[..t_count * cfg.n_ff], t_count, &mut fproj[..t_count * d], pool, avx2_fma, ffn_mode, &mut act_bufs, regroup);
            if prof {
                t_ffn_down += sec_down.elapsed().as_secs_f64();
            }
            for t in 0..t_count {
                rmsnorm(&fproj[t * d..(t + 1) * d], &layer.post_ffw_norm, cfg.norm_eps, &mut post[t * d..(t + 1) * d]);
                for i in 0..d {
                    x[t * d + i] += post[t * d + i];
                }
            }
            if prof {
                t_ffn += sec_ffn.elapsed().as_secs_f64();
            }
        }
        chunk_start += t_count;
    }

    if compute_logits_last {
        let last_t = (token_ids.len() - 1) % CHUNK;
        rmsnorm(&x[last_t * d..(last_t + 1) * d], &model.output_norm, cfg.norm_eps, &mut sb.x_final);
        compute_lm_head(model, raw, &sb.x_final, &mut sb.x_d, &mut sb.x_q, &mut sb.logits, pool, avx2_fma, mode);
    }
    if prof {
        eprintln!("[electron-profile] tokens={} embed={:.2}s qkv={:.2}s attn={:.2}s oproj={:.2}s ffn={:.2}s gate={:.2}s up={:.2}s down={:.2}s wall={:.2}s", token_ids.len(), t_embed, t_qkv, t_attn, t_oproj, t_ffn, t_ffn_gate, t_ffn_up, t_ffn_down, t_wall.elapsed().as_secs_f64());
    }
    stats
}

pub fn log_softmax_nll(logits: &[f32], target: usize) -> f64 {
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_l {
            max_l = v;
        }
    }
    let mut sum_e = 0.0f64;
    for &v in logits {
        sum_e += ((v - max_l) as f64).exp();
    }
    let log_z = (max_l as f64) + sum_e.ln();
    log_z - (logits[target] as f64)
}

/// Evaluate exact sliding-window cross-entropy NLL over `window_tokens` for positions
/// `>= score_from` (`p -> window_tokens[p + 1]`), using batched prefill + 4-token
/// tiled `lm_head` scoring so WikiText-2 PPL runs 4x faster with minimal RAM.
pub fn eval_window_nll(
    model: &Gemma3Model,
    kv: &mut KvCache,
    sb: &mut ScratchBuffers,
    pool: &ThreadPool,
    avx2_fma: bool,
    window_tokens: &[usize],
    score_from: usize,
    mode: ExecMode,
) -> (f64, usize) {
    if window_tokens.len() < 2 || score_from + 1 >= window_tokens.len() {
        return (0.0, 0);
    }
    const CHUNK: usize = 256;
    let cfg = &model.cfg;
    let raw = model.store.raw();
    let emb_scale = (cfg.n_embd as f32).sqrt();
    let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
    let n_kv_groups = cfg.n_head / cfg.n_kv_head;
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_kv_head * cfg.head_dim;
    let d = cfg.n_embd;
    let n_eval_total = window_tokens.len() - 1;

    let mut x = vec![0.0f32; CHUNK * d];
    let mut xn = vec![0.0f32; CHUNK * d];
    let mut qm = vec![0.0f32; CHUNK * q_dim];
    let mut km = vec![0.0f32; CHUNK * kv_dim];
    let mut vm = vec![0.0f32; CHUNK * kv_dim];
    let mut ctx = vec![0.0f32; CHUNK * q_dim];
    let mut aproj = vec![0.0f32; CHUNK * d];
    let mut post = vec![0.0f32; CHUNK * d];
    let mut fnorm = vec![0.0f32; CHUNK * d];
    let mut gate = vec![0.0f32; CHUNK * cfg.n_ff];
    let mut up = vec![0.0f32; CHUNK * cfg.n_ff];
    let mut fproj = vec![0.0f32; CHUNK * d];
    let mut act_bufs = BatchActBufs::default();
    let mut head_xn = vec![0.0f32; 4 * d];
    let mut head_logits = vec![0.0f32; 4 * cfg.n_vocab];
    let mut head_targets = [0usize; 4];

    let mut total_nll = 0.0f64;
    let mut scored = 0usize;
    let mut chunk_start = 0usize;
    while chunk_start < n_eval_total {
        let t_count = (n_eval_total - chunk_start).min(CHUNK);
        let toks = &window_tokens[chunk_start..chunk_start + t_count];
        for (t, &tok) in toks.iter().enumerate() {
            dequant_row(&model.token_embd, raw, tok, &mut x[t * d..(t + 1) * d]);
            for v in &mut x[t * d..(t + 1) * d] {
                *v *= emb_scale;
            }
        }
        for (l, layer) in model.layers.iter().enumerate() {
            for t in 0..t_count {
                rmsnorm(&x[t * d..(t + 1) * d], &layer.attn_norm, cfg.norm_eps, &mut xn[t * d..(t + 1) * d]);
            }
            let xn_view = &xn[..t_count * d];
            matmat_batched_dispatch(&layer.w_q, raw, xn_view, t_count, &mut qm[..t_count * q_dim], pool, avx2_fma, mode, &mut act_bufs, true);
            matmat_batched_dispatch(&layer.w_k, raw, xn_view, t_count, &mut km[..t_count * kv_dim], pool, avx2_fma, mode, &mut act_bufs, true);
            matmat_batched_dispatch(&layer.w_v, raw, xn_view, t_count, &mut vm[..t_count * kv_dim], pool, avx2_fma, mode, &mut act_bufs, true);
            let is_global = (l + 1) % 6 == 0;
            for t in 0..t_count {
                let pos = chunk_start + t;
                for h in 0..cfg.n_head {
                    let s = t * q_dim + h * cfg.head_dim;
                    rmsnorm(&qm[s..s + cfg.head_dim], &layer.attn_q_norm, cfg.norm_eps, &mut sb.norm_head);
                    qm[s..s + cfg.head_dim].copy_from_slice(&sb.norm_head);
                }
                for h in 0..cfg.n_kv_head {
                    let s = t * kv_dim + h * cfg.head_dim;
                    rmsnorm(&km[s..s + cfg.head_dim], &layer.attn_k_norm, cfg.norm_eps, &mut sb.norm_head);
                    km[s..s + cfg.head_dim].copy_from_slice(&sb.norm_head);
                }
                if is_global {
                    apply_rope_table(&mut qm[t * q_dim..(t + 1) * q_dim], cfg.head_dim, pos, &model.rope_global_cos, &model.rope_global_sin);
                    apply_rope_table(&mut km[t * kv_dim..(t + 1) * kv_dim], cfg.head_dim, pos, &model.rope_global_cos, &model.rope_global_sin);
                } else {
                    apply_rope_table(&mut qm[t * q_dim..(t + 1) * q_dim], cfg.head_dim, pos, &model.rope_local_cos, &model.rope_local_sin);
                    apply_rope_table(&mut km[t * kv_dim..(t + 1) * kv_dim], cfg.head_dim, pos, &model.rope_local_cos, &model.rope_local_sin);
                }
                kv.store(l, pos, &km[t * kv_dim..(t + 1) * kv_dim], &vm[t * kv_dim..(t + 1) * kv_dim]);
                let start_p = if !is_global && pos + 1 > cfg.sliding_window { pos + 1 - cfg.sliding_window } else { 0 };
                let n_past = pos - start_p + 1;
                for h in 0..cfg.n_head {
                    let kv_h = h / n_kv_groups;
                    let kv_head_off = kv_h * cfg.head_dim;
                    let qh = &qm[t * q_dim + h * cfg.head_dim..t * q_dim + (h + 1) * cfg.head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for (idx, p) in (start_p..=pos).enumerate() {
                        let sc = kv.dot_k(l, p, kv_head_off, cfg.head_dim, qh, avx2_fma) * attn_scale;
                        sb.scores[idx] = sc;
                        if sc > max_s { max_s = sc; }
                    }
                    let mut sum_e = 0.0f32;
                    for sc in sb.scores[..n_past].iter_mut() {
                        *sc = (*sc - max_s).exp();
                        sum_e += *sc;
                    }
                    let inv_sum = 1.0 / sum_e;
                    let ctx_off = t * q_dim + h * cfg.head_dim;
                    ctx[ctx_off..ctx_off + cfg.head_dim].fill(0.0);
                    for (idx, p) in (start_p..=pos).enumerate() {
                        kv.accum_v(l, p, kv_head_off, cfg.head_dim, sb.scores[idx] * inv_sum, &mut ctx[ctx_off..ctx_off + cfg.head_dim]);
                    }
                }
            }
            matmat_batched_dispatch(&layer.w_o, raw, &ctx[..t_count * q_dim], t_count, &mut aproj[..t_count * d], pool, avx2_fma, mode, &mut act_bufs, true);
            for t in 0..t_count {
                rmsnorm(&aproj[t * d..(t + 1) * d], &layer.post_attn_norm, cfg.norm_eps, &mut post[t * d..(t + 1) * d]);
                for i in 0..d { x[t * d + i] += post[t * d + i]; }
                rmsnorm(&x[t * d..(t + 1) * d], &layer.ffn_norm, cfg.norm_eps, &mut fnorm[t * d..(t + 1) * d]);
            }
            let fn_view = &fnorm[..t_count * d];
            matmat_batched_dispatch(&layer.w_gate, raw, fn_view, t_count, &mut gate[..t_count * cfg.n_ff], pool, avx2_fma, mode, &mut act_bufs, true);
            matmat_batched_dispatch(&layer.w_up, raw, fn_view, t_count, &mut up[..t_count * cfg.n_ff], pool, avx2_fma, mode, &mut act_bufs, true);
            for idx in 0..t_count * cfg.n_ff {
                gate[idx] = gelu_tanh(gate[idx]) * up[idx];
            }
            matmat_batched_dispatch(&layer.w_down, raw, &gate[..t_count * cfg.n_ff], t_count, &mut fproj[..t_count * d], pool, avx2_fma, mode, &mut act_bufs, true);
            for t in 0..t_count {
                rmsnorm(&fproj[t * d..(t + 1) * d], &layer.post_ffw_norm, cfg.norm_eps, &mut post[t * d..(t + 1) * d]);
                for i in 0..d { x[t * d + i] += post[t * d + i]; }
            }
        }
        // Score all tokens in this chunk at global pos >= score_from in 4-token batches.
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
                    &[(&model.token_embd, &mut head_logits[..batch_n * cfg.n_vocab])],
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

    fn resolve_env_fixture(env_key: &str) -> Option<PathBuf> {
        std::env::var(env_key).ok().map(PathBuf::from).filter(|p| p.exists())
    }

    fn resolve_q8_gguf() -> Option<PathBuf> {
        resolve_env_fixture("ELECTRON_Q8_GGUF")
    }

    fn resolve_p4_elp4() -> Option<PathBuf> {
        resolve_env_fixture("ELECTRON_ELP4")
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            d += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (d / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
    }

    #[test]
    fn gemm_kernel_matches_shard_on_real_matrix() {
        let Some(q8_path) = resolve_q8_gguf() else {
            eprintln!("[SKIP] ELECTRON_Q8_GGUF fixture absent; clean-room skip verified.");
            return;
        };
        let model = Gemma3Model::load(&q8_path, false).unwrap();
        let raw = model.store.raw();
        let pool = ThreadPool::new(4);
        let avx2 = has_avx2_fma();
        let mat = &model.layers[0].w_gate;
        let mut x = vec![0.0f32; mat.cols];
        dequant_row(&model.token_embd, raw, 818, &mut x);
        let mut xd = Vec::new();
        let mut xq: Vec<[i8; 32]> = Vec::new();
        quantize_act_q8(&x, &mut xd, &mut xq);
        let mut out_ref = vec![0.0f32; mat.rows];
        let mut xd2 = Vec::new();
        let mut xq2: Vec<[i8; 32]> = Vec::new();
        let mut stats = ForwardStats::default();
        matvec_dispatch(mat, raw, &x, &mut xd2, &mut xq2, &mut out_ref, &pool, avx2, ExecMode::Q8W8A8Raw, Some(false), &mut stats);
        let mut out_gemm = vec![0.0f32; mat.rows];
        let lut = f16_lut();
        #[cfg(target_arch = "x86_64")]
        unsafe {
            gemm_q8_w8a8_shard_avx2(mat.raw(raw), mat.cols / 32, 0, mat.rows, &xd, &xq, out_gemm.as_mut_ptr(), &lut);
        }
        let cos = cosine(&out_ref, &out_gemm);
        let drift = out_ref.iter().zip(out_gemm.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let scale = out_ref.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        eprintln!("[gemm-diag] rows={} cols={} cos={:.8} drift={:.3e} scale={:.3} rel={:.3e}", mat.rows, mat.cols, cos, drift, scale, drift / scale.max(1e-9));
        assert!(cos >= 0.9999, "gemm diag cos={cos}");
    }

    #[test]
    fn batched_prefill_matches_token_loop() {
        let Some(q8_path) = resolve_q8_gguf() else {
            eprintln!("[SKIP] ELECTRON_Q8_GGUF fixture absent; clean-room skip verified.");
            return;
        };
        let model = Gemma3Model::load(&q8_path, false).unwrap();
        let pool = ThreadPool::new(4);
        let avx2 = has_avx2_fma();
        let check = |label: &str, prompt_ids: &[usize]| {
            let kvn = prompt_ids.len() + 16;
            let t0 = std::time::Instant::now();
            let mut kv_t = model.new_kv(kvn, KvCacheMode::Fp32);
            let mut sb_t = ScratchBuffers::new(&model.cfg);
            let skip_token = std::env::var("ELECTRON_SKIP_TOKEN_LOOP").is_ok();
            if skip_token {
                eprintln!("[{label}] token loop skipped (batched-only timing run)");
            } else {
                eprintln!("[{label}] token loop start: {} tokens", prompt_ids.len());
                for (pos, &tok) in prompt_ids.iter().enumerate() {
                    forward_token_fast(&model, &mut kv_t, &mut sb_t, &pool, avx2, tok, pos, ExecMode::Q8W8A8Raw, None, InjectFaultKind::None, pos + 1 == prompt_ids.len());
                    if (pos + 1) % 32 == 0 || pos + 1 == prompt_ids.len() {
                        let el = t0.elapsed().as_secs_f64();
                        let done = (pos + 1) as f64;
                        let eta = el * ((prompt_ids.len() as f64 - done) / done);
                        eprintln!("[{label}] token loop {}/{} elapsed {:.1}s eta {:.1}s", pos + 1, prompt_ids.len(), el, eta);
                    }
                }
            }
            let token_secs = if skip_token { f64::NAN } else { t0.elapsed().as_secs_f64() };
            eprintln!("[{label}] token loop done in {token_secs:.1}s; batched start");
            let t1 = std::time::Instant::now();
            let mut kv_b = model.new_kv(kvn, KvCacheMode::Fp32);
            let mut sb_b = ScratchBuffers::new(&model.cfg);
            forward_prompt_batched(&model, &mut kv_b, &mut sb_b, &pool, avx2, prompt_ids, 0, ExecMode::Q8W8A8Raw, true, false);
            let batch_secs = t1.elapsed().as_secs_f64();
            if skip_token {
                eprintln!("[{label}] batched-only ntok={} batched={:.2}s", prompt_ids.len(), batch_secs);
                return;
            }
            let cos = cosine(&sb_t.logits, &sb_b.logits);
            let drift = sb_t.logits.iter().zip(sb_b.logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let top_t = sb_t.logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            let top_b = sb_b.logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            eprintln!("[{label}] ntok={} token={:.2}s batched={:.2}s speedup={:.1}x cos={:.6} drift={:.2e} top1 {}=={} ({:?})",
                prompt_ids.len(), token_secs, batch_secs,
                token_secs / batch_secs.max(1e-9), cos, drift, top_t, top_b, model.vocab[top_b]);
            assert_eq!(top_t, top_b, "[{label}] batched changed Top-1");
            assert!(cos >= 0.999, "[{label}] batched cos={cos} < 0.999");
            let max_logit = sb_t.logits.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(drift <= 0.05 * max_logit.max(1.0), "[{label}] batched drift={drift} max_logit={max_logit}");
        };
        let mut short = vec![2usize];
        short.extend(model.encode_text_dp("The capital of France is"));
        check("short", &short);
        let long_text = "The quick brown fox jumps over the lazy dog near the river bank. ".repeat(30);
        let mut long = vec![2usize];
        long.extend(model.encode_text_dp(&long_text));
        assert!(long.len() > 256, "long prompt must exercise chunking, got {}", long.len());
        check("long-multichunk", &long);
    }

    #[test]
    fn electron_1t_vs_4t_deterministic_and_paris_golden() {
        let Some(q8_path) = resolve_q8_gguf() else {
            eprintln!("[SKIP] ELECTRON_Q8_GGUF fixture absent; clean-room skip verified.");
            return;
        };
        let model = Gemma3Model::load(&q8_path, true).unwrap();
        let prompt = model.encode_text_dp("The capital of France is");
        assert_eq!(prompt, &[818, 5279, 529, 7001, 563]);
        let mut full = vec![2usize];
        full.extend(&prompt);

        let run_t = |threads: usize| -> Vec<f32> {
            let pool = ThreadPool::new(threads);
            let mut kv = model.new_kv(32, KvCacheMode::Fp32);
            let mut sb = ScratchBuffers::new(&model.cfg);
            for (pos, &tok) in full.iter().enumerate() {
                forward_token_fast(&model, &mut kv, &mut sb, &pool, has_avx2_fma(), tok, pos, ExecMode::Q8W8A8FusedAbft, None, InjectFaultKind::None, pos + 1 == full.len());
            }
            sb.logits
        };
        let lg1 = run_t(1);
        let lg4 = run_t(4);
        let max_d = lg1.iter().zip(lg4.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_d <= 1e-4, "1T vs 4T drift: {}", max_d);
        let top1 = lg4.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        assert!(model.vocab[top1].contains("Paris"), "got {} ({:?})", top1, model.vocab[top1]);
    }

    #[test]
    fn electron_w8a8_fused_abft_self_heals_weight_and_scale_flips() {
        let Some(q8_path) = resolve_q8_gguf() else {
            eprintln!("[SKIP] ELECTRON_Q8_GGUF fixture absent; clean-room skip verified.");
            return;
        };
        let model = Gemma3Model::load(&q8_path, true).unwrap();
        let prompt = [2usize, 818, 5279, 529, 7001, 563];
        let pool = ThreadPool::new(4);
        let mut sb_c = ScratchBuffers::new(&model.cfg);
        let mut kv_c = model.new_kv(16, KvCacheMode::Fp32);
        for (pos, &tok) in prompt.iter().enumerate() {
            forward_token_fast(&model, &mut kv_c, &mut sb_c, &pool, has_avx2_fma(), tok, pos, ExecMode::Q8W8A8FusedAbft, None, InjectFaultKind::None, pos + 1 == prompt.len());
        }
        for f in [
            InjectFaultKind::WeightBitFlip { block: 0, lane: 3 },
            InjectFaultKind::ScaleBitFlip { block: 0, bit_mask: 0x04 },
        ] {
            let mut kv = model.new_kv(16, KvCacheMode::Fp32);
            let mut sb = ScratchBuffers::new(&model.cfg);
            let mut healed = 0usize;
            for (pos, &tok) in prompt.iter().enumerate() {
                let fi = if pos + 1 == prompt.len() { f } else { InjectFaultKind::None };
                let st = forward_token_fast(&model, &mut kv, &mut sb, &pool, has_avx2_fma(), tok, pos, ExecMode::Q8W8A8FusedAbft, None, fi, pos + 1 == prompt.len());
                healed += st.abft_faults_healed;
            }
            assert_eq!(healed, 1);
            let drift = sb_c.logits.iter().zip(sb.logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(drift <= 1e-5, "healing drift={}", drift);
        }
    }

    #[test]
    fn electron_kv_q8_matches_kv_fp32() {
        let Some(q8_path) = resolve_q8_gguf() else {
            eprintln!("[SKIP] ELECTRON_Q8_GGUF fixture absent; clean-room skip verified.");
            return;
        };
        let model = Gemma3Model::load(&q8_path, false).unwrap();
        let prompt = [2usize, 818, 5279, 529, 7001, 563];
        let pool = ThreadPool::new(4);
        let mut sb_fp = ScratchBuffers::new(&model.cfg);
        let mut kv_fp = model.new_kv(32, KvCacheMode::Fp32);
        let mut sb_q8 = ScratchBuffers::new(&model.cfg);
        let mut kv_q8 = model.new_kv(32, KvCacheMode::Q8);
        assert!(kv_q8.memory_bytes() < kv_fp.memory_bytes() / 3);
        for (pos, &tok) in prompt.iter().enumerate() {
            let lg_flag = pos + 1 == prompt.len();
            forward_token_fast(&model, &mut kv_fp, &mut sb_fp, &pool, has_avx2_fma(), tok, pos, ExecMode::Q8W8A8Raw, None, InjectFaultKind::None, lg_flag);
            forward_token_fast(&model, &mut kv_q8, &mut sb_q8, &pool, has_avx2_fma(), tok, pos, ExecMode::Q8W8A8Raw, None, InjectFaultKind::None, lg_flag);
        }
        let cos = cosine(&sb_fp.logits, &sb_q8.logits);
        let top_fp = sb_fp.logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        let top_q8 = sb_q8.logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        assert_eq!(top_fp, top_q8, "KV Q8 changed Top-1 prediction");
        assert!(cos >= 0.996, "KV Q8 cos={} < 0.996", cos);
    }

    #[test]
    fn electron_elp4_base4_loads_generates_paris_and_heals_abft() {
        let Some(p4_path) = resolve_p4_elp4() else {
            eprintln!("[SKIP] ELECTRON_ELP4 fixture absent; clean-room skip verified.");
            return;
        };
        let model = Gemma3Model::load(&p4_path, true).unwrap();
        let prompt = [2usize, 818, 5279, 529, 7001, 563];
        let pool = ThreadPool::new(4);
        let mut sb_clean = ScratchBuffers::new(&model.cfg);
        let mut kv_c = model.new_kv(32, KvCacheMode::Q8);
        for (pos, &tok) in prompt.iter().enumerate() {
            let st = forward_token_fast(&model, &mut kv_c, &mut sb_clean, &pool, has_avx2_fma(), tok, pos, ExecMode::Base4Abft, None, InjectFaultKind::None, pos + 1 == prompt.len());
            assert_eq!(st.abft_checks_failed, 0);
        }
        let top1 = sb_clean.logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        assert!(model.vocab[top1].contains("Paris"), "Base-4 P4_3 predicted {} ({:?})", top1, model.vocab[top1]);

        for f in [
            InjectFaultKind::WeightBitFlip { block: 0, lane: 3 },
            InjectFaultKind::ScaleBitFlip { block: 0, bit_mask: 0x04 },
        ] {
            let mut kv_f = model.new_kv(32, KvCacheMode::Q8);
            let mut sb_f = ScratchBuffers::new(&model.cfg);
            let mut healed = 0usize;
            for (pos, &tok) in prompt.iter().enumerate() {
                let fi = if pos + 1 == prompt.len() { f } else { InjectFaultKind::None };
                let st = forward_token_fast(&model, &mut kv_f, &mut sb_f, &pool, has_avx2_fma(), tok, pos, ExecMode::Base4Abft, None, fi, pos + 1 == prompt.len());
                healed += st.abft_faults_healed;
            }
            assert_eq!(healed, 1);
            let drift = sb_clean.logits.iter().zip(sb_f.logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(drift <= 1e-5, "P4_3 healing drift={}", drift);
        }
    }

    #[test]
    fn electron_abft_montecarlo_50_faults_q8_and_p43() {
        let Some(q8_path) = resolve_q8_gguf() else {
            eprintln!("[SKIP] ELECTRON_Q8_GGUF fixture absent; clean-room skip verified.");
            return;
        };
        let Some(p4_path) = resolve_p4_elp4() else {
            eprintln!("[SKIP] ELECTRON_ELP4 fixture absent; clean-room skip verified.");
            return;
        };
        let pool = ThreadPool::new(4);
        let q8 = Gemma3Model::load(&q8_path, true).unwrap();
        let (t1, h1, d1) = run_abft_montecarlo_faults(&q8, &pool, has_avx2_fma(), 50, 12345);
        assert_eq!(h1, t1, "Q8 Monte-Carlo missed fault");
        assert!(d1 <= 1e-5);

        let p4 = Gemma3Model::load(&p4_path, true).unwrap();
        let (t2, h2, d2) = run_abft_montecarlo_faults(&p4, &pool, has_avx2_fma(), 50, 67890);
        assert_eq!(h2, t2, "P4_3 Monte-Carlo missed fault");
        assert!(d2 <= 1e-5);
    }
}
