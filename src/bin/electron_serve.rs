//! electron_serve: OpenAI-compatible & multi-modal HTTP server over electron (NT Core).
//!
//! Usage: electron_serve <model.gguf|elp4> [port] [--threads N] [--kv fp32|q8] [--abft]
//! Routes:
//!   GET  /health                  -> {"status":"ok", ...} + HotSwapManager state
//!   GET  /v1/models               -> active model metadata & memory budget
//!   POST /v1/chat/completions     -> OpenAI-compatible SSE + JSON (Gemma-3 / Qwen2 / BitNet)

use electron::bitnet::{pld_draft_tokens, BitNetBatchScratch, BitNetKv, BitNetModel};
use electron::gemma3::{
    forward_prompt_batched, forward_token_fast, ExecMode, Gemma3Model, InjectFaultKind,
    ScratchBuffers,
};
use electron::kv::KvCacheMode;
use electron::lifecycle::{HotSwapManager, MemoryBudgetGuard, Modality, ModelSpec};
use electron::pool::ThreadPool;
use electron::simd::has_avx2_fma;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

struct Gemma3Engine {
    model: Gemma3Model,
    pool: ThreadPool,
    avx2: bool,
    kv_q8: bool,
    exec_mode: ExecMode,
    session_tokens: Vec<usize>,
    session_kv: Option<electron::kv::KvCache>,
}

struct Qwen2Engine {
    model: electron::qwen2::Qwen2Model,
    pool: ThreadPool,
    avx2: bool,
    kv_q8: bool,
    session_tokens: Vec<usize>,
    session_kv: Option<electron::kv::KvCache>,
}

struct BitNetEngine {
    model: BitNetModel,
    pld_enabled: bool,
    batch_scratch: BitNetBatchScratch,
}

enum ResidentModel {
    Gemma3(Box<Gemma3Engine>),
    Qwen2(Box<Qwen2Engine>),
    BitNet(Box<BitNetEngine>),
}

struct UnifiedServer {
    lang_path: String,
    lang_arch: String,
    lang_threads: usize,
    lang_kv_q8: bool,
    lang_abft: bool,
    lang_file_mb: f64,
    lang_est_rss_mb: f64,
    model_name: String,
    mgr: HotSwapManager,
    slot: Option<ResidentModel>,
}

impl UnifiedServer {
    fn lang_spec(&self) -> ModelSpec {
        ModelSpec {
            id: self.model_name.clone(),
            modality: Modality::Language,
            file_mb: self.lang_file_mb,
            est_peak_rss_mb: self.lang_est_rss_mb,
        }
    }

    fn load_language_slot_inner(
        lang_path: &str,
        lang_arch: &str,
        threads: usize,
        kv_q8: bool,
        abft: bool,
    ) -> Result<ResidentModel, String> {
        match lang_arch {
            "bitnet-b1.58" => {
                if std::env::var("ELECTRON_THREADS").is_err() {
                    std::env::set_var("ELECTRON_THREADS", threads.to_string());
                }
                let model = BitNetModel::load(Path::new(lang_path)).map_err(|e| e.to_string())?;
                let pld_enabled = std::env::var("ELECTRON_PLD").map(|v| v == "1").unwrap_or(false);
                Ok(ResidentModel::BitNet(Box::new(BitNetEngine {
                    model,
                    pld_enabled,
                    batch_scratch: BitNetBatchScratch::new(),
                })))
            }
            "qwen2" => {
                let model = electron::qwen2::Qwen2Model::load(Path::new(lang_path)).map_err(|e| e.to_string())?;
                Ok(ResidentModel::Qwen2(Box::new(Qwen2Engine {
                    model,
                    pool: ThreadPool::new(threads),
                    avx2: has_avx2_fma(),
                    kv_q8,
                    session_tokens: Vec::new(),
                    session_kv: None,
                })))
            }
            _ => {
                let model = Gemma3Model::load(Path::new(lang_path), abft).map_err(|e| e.to_string())?;
                Ok(ResidentModel::Gemma3(Box::new(Gemma3Engine {
                    model,
                    pool: ThreadPool::new(threads),
                    avx2: has_avx2_fma(),
                    kv_q8,
                    exec_mode: if abft { ExecMode::Q8W8A8FusedAbft } else { ExecMode::Q8W8A8Raw },
                    session_tokens: Vec::new(),
                    session_kv: None,
                })))
            }
        }
    }

    fn load_language_slot(&self) -> Result<ResidentModel, String> {
        Self::load_language_slot_inner(
            &self.lang_path,
            &self.lang_arch,
            self.lang_threads,
            self.lang_kv_q8,
            self.lang_abft,
        )
    }

    fn ensure_language(&mut self) -> Result<(), String> {
        if matches!(
            self.slot,
            Some(ResidentModel::Gemma3(_) | ResidentModel::Qwen2(_) | ResidentModel::BitNet(_))
        ) {
            return Ok(());
        }
        let spec = self.lang_spec();
        let lang_path = self.lang_path.clone();
        let lang_arch = self.lang_arch.clone();
        let threads = self.lang_threads;
        let kv_q8 = self.lang_kv_q8;
        let abft = self.lang_abft;
        self.mgr.swap(spec, &mut self.slot, 24.0, false, move |_| {
            Self::load_language_slot_inner(&lang_path, &lang_arch, threads, kv_q8, abft)
        }).map(|_| ())
    }

    fn active_engine_tag(&self) -> &'static str {
        match self.slot {
            Some(ResidentModel::Gemma3(_)) => "electron-gemma3",
            Some(ResidentModel::Qwen2(_)) => "electron-qwen2",
            Some(ResidentModel::BitNet(_)) => "electron-bitnet",
            None => "electron-idle",
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn sample_token(logits: &[f32], temp: f32, rng: &mut Rng) -> usize {
    if temp <= 0.0 || !temp.is_finite() {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i;
            }
        }
        return best;
    }
    let k = 40usize.min(logits.len());
    let mut vals: Vec<f32> = logits.to_vec();
    if k > 0 && k < vals.len() {
        vals.select_nth_unstable_by(k - 1, |a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    }
    let threshold = if k > 0 { vals[k - 1] } else { f32::NEG_INFINITY };
    let idx: Vec<usize> = (0..logits.len()).filter(|&i| logits[i] >= threshold).collect();
    let max_l = idx.iter().map(|&i| logits[i] / temp).fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f64;
    let mut probs: Vec<f64> = Vec::with_capacity(idx.len());
    for &i in &idx {
        let p = ((logits[i] / temp) - max_l).exp() as f64;
        probs.push(p);
        sum += p;
    }
    let mut r = (rng.next_u64() as f64 / u64::MAX as f64) * sum;
    for (j, &i) in idx.iter().enumerate() {
        r -= probs[j];
        if r <= 0.0 {
            return i;
        }
    }
    idx[0]
}

fn content_text(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn build_gemma3_prompt(model: &Gemma3Model, messages: &[serde_json::Value]) -> Vec<usize> {
    let bos = model.vocab_map.get("<bos>").copied().unwrap_or(2);
    let sot = model.vocab_map.get("<start_of_turn>").copied().unwrap_or(105);
    let eot = model.vocab_map.get("<end_of_turn>").copied().unwrap_or(106);
    let nl = model.vocab_map.get("\n").or_else(|| model.vocab_map.get("<0x0A>")).copied().unwrap_or(107);
    let mut system: Option<String> = None;
    let mut turns: Vec<(String, String)> = Vec::new();
    for m in messages {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user").to_string();
        let text = content_text(m.get("content").unwrap_or(&serde_json::Value::Null));
        if role == "system" && turns.is_empty() {
            system = Some(text);
        } else {
            turns.push((if role == "assistant" { "model".to_string() } else { role }, text));
        }
    }
    if let Some(sys) = &system {
        if let Some(first) = turns.first_mut() {
            if first.0 == "user" {
                first.1 = format!("{sys}\n\n{}", first.1);
            }
        } else {
            turns.push(("user".to_string(), sys.clone()));
        }
    }
    let mut ids = vec![bos];
    for (role, text) in &turns {
        ids.push(sot);
        ids.extend(model.encode_text_dp(role));
        ids.push(nl);
        ids.extend(model.encode_text_dp(text));
        ids.push(eot);
        ids.push(nl);
    }
    ids.push(sot);
    ids.extend(model.encode_text_dp("model"));
    ids.push(nl);
    ids
}

fn generate_gemma3(engine: &mut Gemma3Engine, prompt_ids: &[usize], max_new: usize, temp: f32, on_token: &mut dyn FnMut(&str) -> bool) -> (Vec<usize>, f64) {
    let kv_mode = if engine.kv_q8 { KvCacheMode::Q8 } else { KvCacheMode::Fp32 };
    let need_ctx = prompt_ids.len() + max_new + 8;
    let mut kv = match engine.session_kv.take() {
        Some(k) if k.max_ctx >= need_ctx => k,
        _ => {
            engine.session_tokens.clear();
            engine.model.new_kv(need_ctx.min(4096).max(2048), kv_mode)
        }
    };
    let common = if engine.session_tokens.is_empty() {
        0
    } else {
        engine.session_tokens.iter().zip(prompt_ids.iter()).take_while(|(a, b)| a == b).count()
    };
    let start_pos = if common >= 32 {
        if common == prompt_ids.len() && common > 0 { common - 1 } else { common }
    } else {
        0
    };
    let mut sb = ScratchBuffers::new(&engine.model.cfg);
    let mut rng = Rng(0x5EBA_C001);
    let suffix = &prompt_ids[start_pos..];
    let regroup = std::env::var("ELECTRON_PREFILL_REGROUP").is_ok() && suffix.len() <= 128;
    if suffix.len() >= 4 {
        let _ = forward_prompt_batched(&engine.model, &mut kv, &mut sb, &engine.pool, engine.avx2, suffix, start_pos, engine.exec_mode, true, regroup);
    } else {
        for (pos, &tok) in prompt_ids.iter().enumerate().skip(start_pos) {
            let _ = forward_token_fast(&engine.model, &mut kv, &mut sb, &engine.pool, engine.avx2, tok, pos, engine.exec_mode, None, InjectFaultKind::None, pos + 1 == prompt_ids.len());
        }
    }
    let mut out: Vec<usize> = Vec::new();
    let mut emitted = String::new();
    let t0 = Instant::now();
    let mut next = sample_token(&sb.logits, temp, &mut rng);
    for _ in 0..max_new {
        let is_stop = engine.model.vocab.get(next).map(|t| t == "<end_of_turn>" || t == "<eos>").unwrap_or(false);
        if is_stop || next >= engine.model.vocab.len() {
            break;
        }
        out.push(next);
        let full = engine.model.decode_tokens(&out);
        if full.len() > emitted.len() && full.is_char_boundary(emitted.len()) {
            let delta = full[emitted.len()..].to_string();
            if !delta.is_empty() {
                emitted = full;
                if !on_token(&delta) {
                    break;
                }
            }
        }
        let pos = prompt_ids.len() + out.len() - 1;
        if pos >= engine.model.cfg.n_ctx {
            break;
        }
        let _ = forward_token_fast(&engine.model, &mut kv, &mut sb, &engine.pool, engine.avx2, next, pos, engine.exec_mode, None, InjectFaultKind::None, true);
        next = sample_token(&sb.logits, temp, &mut rng);
    }
    let secs = t0.elapsed().as_secs_f64();
    let mut session: Vec<usize> = prompt_ids.to_vec();
    session.extend_from_slice(&out);
    if session.len() < kv.max_ctx.saturating_sub(64) {
        engine.session_tokens = session;
    } else {
        engine.session_tokens.clear();
    }
    engine.session_kv = Some(kv);
    (out, secs)
}

fn build_bitnet_prompt(model: &BitNetModel, messages: &[serde_json::Value]) -> Vec<u32> {
    let mut system: Option<String> = None;
    let mut turns: Vec<(String, String)> = Vec::new();
    for m in messages {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user").to_string();
        let text = content_text(m.get("content").unwrap_or(&serde_json::Value::Null));
        if role == "system" && turns.is_empty() {
            system = Some(text);
        } else {
            turns.push((if role == "assistant" { "assistant".to_string() } else { "user".to_string() }, text));
        }
    }
    if let Some(sys) = &system {
        if let Some(first) = turns.first_mut() {
            if first.0 == "user" {
                first.1 = format!("{sys}\n\n{}", first.1);
            }
        } else {
            turns.push(("user".to_string(), sys.clone()));
        }
    }
    let mut ids: Vec<u32> = Vec::new();
    for (role, text) in &turns {
        let piece = if role == "assistant" {
            text.clone()
        } else {
            format!("Human: {text}\n\nBITNETAssistant: ")
        };
        let piece_ids = model.tokenizer.encode(&piece);
        if ids.is_empty() {
            ids.extend(piece_ids);
        } else {
            let skip = if piece_ids.first() == Some(&model.tokenizer.bos) { 1 } else { 0 };
            ids.extend(piece_ids.into_iter().skip(skip));
        }
        if role == "assistant" {
            ids.push(model.tokenizer.eos);
        }
    }
    if ids.is_empty() {
        ids = model.tokenizer.encode("");
    }
    ids
}

fn generate_bitnet(engine: &mut BitNetEngine, prompt_ids: &[u32], max_new: usize, temp: f32, on_token: &mut dyn FnMut(&str) -> bool) -> (Vec<u32>, f64) {
    let kv_dim = engine.model.cfg.n_kv_head * engine.model.cfg.head_dim;
    let mut kv = BitNetKv::new(engine.model.cfg.n_layers, 1024, kv_dim);
    let mut logits: Vec<f32> = if engine.model.supports_batched_prefill() {
        engine.model.forward_prompt_batched(&mut kv, prompt_ids, 0).expect("bitnet batched prefill")
    } else {
        let mut l = Vec::new();
        for (pos, &tok) in prompt_ids.iter().enumerate() {
            l = engine.model.forward_token(&mut kv, tok, pos).expect("bitnet prefill forward");
        }
        l
    };
    let mut rng = Rng(0x5EBA_C001);
    let t0 = Instant::now();
    let mut next_usize = sample_token(&logits, temp, &mut rng);
    let mut out: Vec<u32> = Vec::new();
    let mut history: Vec<u32> = prompt_ids.to_vec();
    let mut emitted = String::new();
    let stop_im_sep = engine.model.tokenizer.special_id("<|im_sep|>");
    let mut cur_pos = prompt_ids.len();

    let emit_visible = |out: &[u32], emitted: &mut String, on_token: &mut dyn FnMut(&str) -> bool| -> (bool, bool) {
        let full = engine.model.tokenizer.decode(out);
        let mut stop_at: Option<usize> = None;
        for marker in ["<|im_sep|>", "<|eot_id|>", "\nHuman:"] {
            if let Some(i) = full.find(marker) {
                stop_at = Some(stop_at.map_or(i, |c: usize| c.min(i)));
            }
        }
        let visible_end = match stop_at {
            Some(i) => i,
            None => {
                let mut e = full.len().saturating_sub(10);
                while e > emitted.len() && !full.is_char_boundary(e) {
                    e -= 1;
                }
                e.max(emitted.len())
            }
        };
        if visible_end > emitted.len() && full.is_char_boundary(emitted.len()) && full.is_char_boundary(visible_end) {
            let delta = full[emitted.len()..visible_end].to_string();
            if !delta.is_empty() {
                *emitted = full[..visible_end].to_string();
                if !on_token(&delta) {
                    return (true, true);
                }
            }
        }
        (stop_at.is_some(), false)
    };

    while out.len() < max_new {
        if next_usize == engine.model.tokenizer.eos as usize
            || Some(next_usize as u32) == stop_im_sep
            || next_usize >= engine.model.cfg.vocab
        {
            break;
        }
        let next = next_usize as u32;
        out.push(next);
        history.push(next);
        let (hit_marker, disconnected) = emit_visible(&out, &mut emitted, on_token);
        if hit_marker || disconnected || out.len() >= max_new || cur_pos + 1 >= 1024 {
            break;
        }
        let draft = if engine.pld_enabled && temp <= 0.0 {
            pld_draft_tokens(&history, (max_new - out.len()).min(3).min(1023 - cur_pos))
        } else {
            Vec::new()
        };
        if draft.is_empty() {
            logits = engine.model.forward_token(&mut kv, next, cur_pos).expect("bitnet decode forward");
            cur_pos += 1;
            next_usize = sample_token(&logits, temp, &mut rng);
        } else {
            let mut batch = Vec::with_capacity(1 + draft.len());
            batch.push(next);
            batch.extend_from_slice(&draft);
            let vocab = engine.model.cfg.vocab;
            let all_l = engine
                .model
                .forward_verify_batch_with_scratch(&mut kv, &batch, cur_pos, &mut engine.batch_scratch)
                .expect("bitnet verify");
            let mut acc = 0usize;
            for j in 0..draft.len() {
                let v = sample_token(&all_l[j * vocab..(j + 1) * vocab], 0.0, &mut rng) as u32;
                if v == draft[j]
                    && v != engine.model.tokenizer.eos
                    && Some(v) != stop_im_sep
                    && (v as usize) < vocab
                    && out.len() < max_new
                {
                    out.push(v);
                    history.push(v);
                    acc += 1;
                    let (hm, dc) = emit_visible(&out, &mut emitted, on_token);
                    if hm || dc {
                        return (out, t0.elapsed().as_secs_f64());
                    }
                } else {
                    next_usize = v as usize;
                    break;
                }
            }
            if acc == draft.len() {
                let k = draft.len();
                next_usize = sample_token(&all_l[k * vocab..(k + 1) * vocab], 0.0, &mut rng);
            }
            cur_pos += 1 + acc;
        }
    }
    let full = engine.model.tokenizer.decode(&out);
    let mut end = full.len();
    for marker in ["<|im_sep|>", "<|eot_id|>", "\nHuman:"] {
        if let Some(i) = full.find(marker) {
            end = end.min(i);
        }
    }
    while end > emitted.len() && !full.is_char_boundary(end) {
        end -= 1;
    }
    if end > emitted.len() && full.is_char_boundary(emitted.len()) {
        let delta = full[emitted.len()..end].to_string();
        if !delta.is_empty() {
            let _ = on_token(&delta);
        }
    }
    (out, t0.elapsed().as_secs_f64())
}

fn build_qwen2_prompt(model: &electron::qwen2::Qwen2Model, messages: &[serde_json::Value]) -> Vec<u32> {
    let mut turns: Vec<(String, String)> = Vec::new();
    let mut sys = String::from("You are a helpful assistant.");
    for m in messages {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let content = content_text(m.get("content").unwrap_or(&serde_json::Value::Null));
        if role == "system" {
            sys = content;
        } else {
            turns.push((role.to_string(), content));
        }
    }
    let im_start = model.tokenizer.special_id("<|im_start|>");
    let im_end = model.tokenizer.special_id("<|im_end|>");
    let mut ids: Vec<u32> = Vec::new();
    let push_turn = |ids: &mut Vec<u32>, role: &str, content: &str| {
        if let (Some(s), Some(e)) = (im_start, im_end) {
            ids.push(s);
            ids.extend(model.tokenizer.encode(&format!("{role}\n")));
            ids.extend(model.tokenizer.encode(content));
            ids.push(e);
            ids.extend(model.tokenizer.encode("\n"));
        } else {
            ids.extend(model.tokenizer.encode(&format!("{role}: {content}\n")));
        }
    };
    push_turn(&mut ids, "system", &sys);
    for (role, text) in &turns {
        push_turn(&mut ids, role, text);
    }
    if let Some(s) = im_start {
        ids.push(s);
        ids.extend(model.tokenizer.encode("assistant\n"));
    }
    ids
}

fn generate_qwen2(engine: &mut Qwen2Engine, prompt_ids: &[u32], max_new: usize, temp: f32, on_token: &mut dyn FnMut(&str) -> bool) -> (Vec<u32>, f64) {
    let prompt_usize: Vec<usize> = prompt_ids.iter().map(|&t| t as usize).collect();
    let kv_mode = if engine.kv_q8 { KvCacheMode::Q8 } else { KvCacheMode::Fp32 };
    let need_ctx = (prompt_usize.len() + max_new + 8).min(engine.model.cfg.n_ctx);
    let mut kv = match engine.session_kv.take() {
        Some(k) if k.max_ctx >= need_ctx => k,
        _ => {
            engine.session_tokens.clear();
            engine.model.new_kv(need_ctx.max(1024).min(engine.model.cfg.n_ctx), kv_mode)
        }
    };
    let common = if engine.session_tokens.is_empty() {
        0
    } else {
        engine.session_tokens.iter().zip(prompt_usize.iter()).take_while(|(a, b)| a == b).count()
    };
    let start_pos = if common >= 16 {
        if common == prompt_usize.len() && common > 0 { common - 1 } else { common }
    } else {
        0
    };
    let mut sb = electron::qwen2::Qwen2Scratch::new(&engine.model.cfg, kv.max_ctx);
    let suffix = &prompt_usize[start_pos..];
    if suffix.len() >= 4 {
        electron::qwen2::forward_prompt_qwen2_batched(&engine.model, &mut kv, &mut sb, &engine.pool, engine.avx2, suffix, start_pos, true);
    } else {
        for (pos, &tok) in prompt_usize.iter().enumerate().skip(start_pos) {
            electron::qwen2::forward_token_qwen2(&engine.model, &mut kv, &mut sb, &engine.pool, engine.avx2, tok, pos, pos + 1 == prompt_usize.len());
        }
    }
    let mut rng = Rng(0x5EBA_C001);
    let t0 = Instant::now();
    let mut next_usize = sample_token(&sb.logits, temp, &mut rng);
    let mut out: Vec<u32> = Vec::new();
    let mut emitted = String::new();
    let im_end = engine.model.tokenizer.special_id("<|im_end|>");
    let eot = engine.model.tokenizer.special_id("<|endoftext|>");
    for _ in 0..max_new {
        if next_usize == engine.model.tokenizer.eos as usize
            || Some(next_usize as u32) == im_end
            || Some(next_usize as u32) == eot
            || next_usize >= engine.model.cfg.n_vocab
        {
            break;
        }
        out.push(next_usize as u32);
        let full = engine.model.tokenizer.decode(&out);
        if full.len() > emitted.len() && full.is_char_boundary(emitted.len()) {
            let delta = full[emitted.len()..].to_string();
            if !delta.is_empty() {
                emitted = full;
                if !on_token(&delta) {
                    break;
                }
            }
        }
        let pos = prompt_usize.len() + out.len() - 1;
        if pos + 1 >= kv.max_ctx {
            break;
        }
        electron::qwen2::forward_token_qwen2(&engine.model, &mut kv, &mut sb, &engine.pool, engine.avx2, next_usize, pos, true);
        next_usize = sample_token(&sb.logits, temp, &mut rng);
    }
    let secs = t0.elapsed().as_secs_f64();
    let mut session = prompt_usize;
    session.extend(out.iter().map(|&t| t as usize));
    if session.len() < kv.max_ctx.saturating_sub(64) {
        engine.session_tokens = session;
    } else {
        engine.session_tokens.clear();
    }
    engine.session_kv = Some(kv);
    (out, secs)
}

fn json_escape(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string())
}

fn respond(stream: &mut TcpStream, code: u32, ctype: &str, body: &str) {
    let status_text = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        _ => "Internal Server Error",
    };
    let _ = write!(
        stream,
        "HTTP/1.1 {code} {status_text}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let _ = stream.flush();
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

fn handle_chat_unified(srv: &mut UnifiedServer, body: &serde_json::Value, stream: &mut TcpStream) {
    if let Err(reason) = srv.ensure_language() {
        respond(stream, 400, "application/json", &format!("{{\"error\":{}}}", json_escape(&reason)));
        return;
    }
    let messages: Vec<serde_json::Value> = body.get("messages").and_then(|m| m.as_array()).cloned().unwrap_or_default();
    let max_tokens = body.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(240) as usize;
    let temp = body.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.7) as f32;
    let want_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let model_name = srv.model_name.clone();

    match srv.slot.as_mut() {
        Some(ResidentModel::Gemma3(engine)) => {
            let prompt_ids = build_gemma3_prompt(&engine.model, &messages);
            let prompt_len = prompt_ids.len();
            if prompt_len > 1800 {
                respond(stream, 400, "application/json", "{\"error\":\"prompt too long for electron (1800 token limit)\"}");
                return;
            }
            let max_tokens = if prompt_len + max_tokens + 8 > 2048 { (2048 - 8 - prompt_len).max(1) } else { max_tokens.max(1) };
            if want_stream {
                let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    generate_gemma3(engine, &prompt_ids, max_tokens, temp, &mut |delta| {
                        let chunk = format!("data: {}\n\n", serde_json::json!({"choices": [{"delta": {"content": delta}}]}));
                        stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
                    })
                }));
                let _ = write!(stream, "data: [DONE]\n\n");
                let _ = stream.flush();
            } else {
                let mut full = String::new();
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    generate_gemma3(engine, &prompt_ids, max_tokens, temp, &mut |d| { full.push_str(d); true })
                })) {
                    Ok((ids, _)) => {
                        let body_out = serde_json::json!({
                            "id": "electron",
                            "object": "chat.completion",
                            "model": model_name,
                            "choices": [{"message": {"role": "assistant", "content": full}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": prompt_len, "completion_tokens": ids.len(), "total_tokens": prompt_len + ids.len()}
                        }).to_string();
                        respond(stream, 200, "application/json", &body_out);
                    }
                    Err(_) => respond(stream, 500, "application/json", "{\"error\":\"generation panicked\"}"),
                }
            }
        }
        Some(ResidentModel::Qwen2(engine)) => {
            let prompt_ids = build_qwen2_prompt(&engine.model, &messages);
            let prompt_len = prompt_ids.len();
            if prompt_len + 8 >= engine.model.cfg.n_ctx {
                respond(stream, 400, "application/json", "{\"error\":\"prompt exceeds qwen2 context limit\"}");
                return;
            }
            let max_tokens = max_tokens.min(engine.model.cfg.n_ctx - prompt_len - 1).max(1);
            if want_stream {
                let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    generate_qwen2(engine, &prompt_ids, max_tokens, temp, &mut |delta| {
                        let chunk = format!("data: {}\n\n", serde_json::json!({"choices": [{"delta": {"content": delta}}]}));
                        stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
                    })
                }));
                let _ = write!(stream, "data: [DONE]\n\n");
                let _ = stream.flush();
            } else {
                let mut full = String::new();
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    generate_qwen2(engine, &prompt_ids, max_tokens, temp, &mut |d| { full.push_str(d); true })
                })) {
                    Ok((ids, _)) => {
                        let body_out = serde_json::json!({
                            "id": "electron-qwen2",
                            "object": "chat.completion",
                            "model": model_name,
                            "choices": [{"message": {"role": "assistant", "content": full}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": prompt_len, "completion_tokens": ids.len(), "total_tokens": prompt_len + ids.len()}
                        }).to_string();
                        respond(stream, 200, "application/json", &body_out);
                    }
                    Err(_) => respond(stream, 500, "application/json", "{\"error\":\"generation panicked\"}"),
                }
            }
        }
        Some(ResidentModel::BitNet(engine)) => {
            let prompt_ids = build_bitnet_prompt(&engine.model, &messages);
            let prompt_len = prompt_ids.len();
            if prompt_len > 900 {
                respond(stream, 400, "application/json", "{\"error\":\"prompt too long for bitnet endpoint (900 token limit)\"}");
                return;
            }
            let max_tokens = if prompt_len + max_tokens + 8 > 1024 { (1024 - 8 - prompt_len).max(1) } else { max_tokens.max(1) };
            if want_stream {
                let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    generate_bitnet(engine, &prompt_ids, max_tokens, temp, &mut |delta| {
                        let chunk = format!("data: {}\n\n", serde_json::json!({"choices": [{"delta": {"content": delta}}]}));
                        stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
                    })
                }));
                let _ = write!(stream, "data: [DONE]\n\n");
                let _ = stream.flush();
            } else {
                let mut full = String::new();
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    generate_bitnet(engine, &prompt_ids, max_tokens, temp, &mut |d| { full.push_str(d); true })
                })) {
                    Ok((ids, _)) => {
                        let body_out = serde_json::json!({
                            "id": "electron-bitnet",
                            "object": "chat.completion",
                            "model": model_name,
                            "choices": [{"message": {"role": "assistant", "content": full}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": prompt_len, "completion_tokens": ids.len(), "total_tokens": prompt_len + ids.len()}
                        }).to_string();
                        respond(stream, 200, "application/json", &body_out);
                    }
                    Err(_) => respond(stream, 500, "application/json", "{\"error\":\"generation panicked\"}"),
                }
            }
        }
        _ => respond(stream, 500, "application/json", "{\"error\":\"language slot unavailable\"}"),
    }
}

fn handle_client(mut stream: TcpStream, srv: &mut UnifiedServer) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    let header_end;
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = find_header_end(&buf) {
                    header_end = pos;
                    break;
                }
                if buf.len() > 4_000_000 {
                    respond(&mut stream, 413, "application/json", "{\"error\":\"too large\"}");
                    return;
                }
            }
            Err(_) => return,
        }
    }
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut content_length: usize = 0;
    for line in head.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("content-length:") {
            content_length = rest.trim().parse().unwrap_or(0);
        }
    }
    let mut body_bytes: Vec<u8> = buf[header_end..].to_vec();
    while body_bytes.len() < content_length {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => body_bytes.extend_from_slice(&chunk[..n]),
            Err(_) => break,
        }
    }
    let first_line = head.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");

    if method == "GET" && (path == "/health" || path == "/v1/health") {
        let st = srv.mgr.status_json();
        let body = serde_json::json!({
            "status": "ok",
            "engine": srv.active_engine_tag(),
            "version": "electron 0.1.0",
            "model": st["active_model"],
            "modality": st["active_modality"],
            "lifecycle_state": st["lifecycle_state"],
            "est_resident_mb": st["est_resident_mb"],
            "hard_rss_cap_mb": st["hard_rss_cap_mb"],
            "swap_count": st["swap_count"],
            "rejected_count": st["rejected_count"],
            "features": ["w8a8-abft", "int8-kv", "memory-budget-guard"],
        })
        .to_string();
        respond(&mut stream, 200, "application/json", &body);
        return;
    }

    if method == "GET" && path == "/v1/models" {
        let st = srv.mgr.status_json();
        let body = serde_json::json!({
            "object": "list",
            "supported_architectures": ["gemma3", "qwen2", "bitnet-b1.58"],
            "lifecycle_state": st["lifecycle_state"],
            "active_modality": st["active_modality"],
            "est_resident_mb": st["est_resident_mb"],
            "hard_rss_cap_mb": st["hard_rss_cap_mb"],
            "swap_count": st["swap_count"],
            "rejected_count": st["rejected_count"],
            "data": [{
                "id": st["active_model"],
                "object": "model",
                "owned_by": "electron",
                "modality": st["active_modality"],
                "engine": srv.active_engine_tag(),
            }]
        })
        .to_string();
        respond(&mut stream, 200, "application/json", &body);
        return;
    }

    if method == "POST" && path == "/v1/chat/completions" {
        let parsed: Result<serde_json::Value, _> = serde_json::from_slice(&body_bytes[..content_length.min(body_bytes.len())]);
        match parsed {
            Ok(v) => handle_chat_unified(srv, &v, &mut stream),
            Err(e) => respond(&mut stream, 400, "application/json", &format!("{{\"error\":{}}}", json_escape(&e.to_string()))),
        }
        return;
    }

    respond(&mut stream, 404, "application/json", "{\"error\":\"not found\"}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_path = args.get(1).cloned().unwrap_or_else(|| {
        eprintln!("usage: electron_serve <model.gguf|elp4> [port] [--threads N] [--kv fp32|q8] [--abft]");
        std::process::exit(2);
    });
    let mut port: u16 = 4737;
    let mut threads: usize = 4;
    let mut kv_q8 = true;
    let mut abft = std::env::var("ELECTRON_ABFT").map(|v| v == "1").unwrap_or(false);
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--kv" if i + 1 < args.len() => { kv_q8 = args[i + 1] == "q8"; i += 2; }
            "--abft" => { abft = true; i += 1; }
            other => { port = other.parse().unwrap_or(port); i += 1; }
        }
    }

    let is_elp4 = model_path.to_ascii_lowercase().ends_with(".elp4");
    let lang_arch = if is_elp4 {
        "gemma3".to_string()
    } else {
        electron::gguf::Gguf::open(Path::new(&model_path))
            .ok()
            .and_then(|g| g.metadata.get_str("general.architecture").map(|s| s.to_string()))
            .unwrap_or_else(|| "gemma3".to_string())
    };
    let file_mb = std::fs::metadata(&model_path).map(|m| m.len() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0);
    let cap_mb = std::env::var("ELECTRON_RSS_CAP_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(2800.0);
    let model_name = PathBuf::from(&model_path)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| model_path.clone());

    let mut srv = UnifiedServer {
        lang_path: model_path.clone(),
        lang_arch: lang_arch.clone(),
        lang_threads: threads,
        lang_kv_q8: kv_q8,
        lang_abft: abft,
        lang_file_mb: file_mb,
        lang_est_rss_mb: file_mb + 96.0,
        model_name: model_name.clone(),
        mgr: HotSwapManager::new(MemoryBudgetGuard::desktop_default(cap_mb)),
        slot: None,
    };

    let spec = srv.lang_spec();
    let initial = srv.load_language_slot().expect("load initial language model");
    srv.mgr.swap(spec, &mut srv.slot, 24.0, false, |_| Ok::<_, String>(initial)).expect("admit initial language model");

    // Warm-up generation so weight pages fault in at startup, not on first user turn.
    let t_warm = Instant::now();
    match srv.slot.as_mut() {
        Some(ResidentModel::Gemma3(engine)) => {
            let warm_ids = build_gemma3_prompt(&engine.model, &[serde_json::json!({"role": "user", "content": "hi"})]);
            let _ = generate_gemma3(engine, &warm_ids, 4, 0.0, &mut |_| true);
        }
        Some(ResidentModel::Qwen2(engine)) => {
            let warm_ids = build_qwen2_prompt(&engine.model, &[serde_json::json!({"role": "user", "content": "hi"})]);
            let _ = generate_qwen2(engine, &warm_ids, 2, 0.0, &mut |_| true);
        }
        Some(ResidentModel::BitNet(engine)) => {
            let kv_dim = engine.model.cfg.n_kv_head * engine.model.cfg.head_dim;
            let mut kv = BitNetKv::new(engine.model.cfg.n_layers, 1024, kv_dim);
            let _ = engine.model.forward_token(&mut kv, engine.model.tokenizer.bos, 0);
        }
        _ => {}
    }
    eprintln!(
        "electron_serve ({}) warmed in {:.2}s | listening on 127.0.0.1:{port} model={} avx2={}",
        srv.active_engine_tag(),
        t_warm.elapsed().as_secs_f64(),
        model_name,
        has_avx2_fma()
    );

    let srv = Arc::new(Mutex::new(srv));
    let listener = TcpListener::bind(("127.0.0.1", port)).expect("bind");
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let srv_ref = Arc::clone(&srv);
                std::thread::spawn(move || {
                    let mut guard = srv_ref.lock().unwrap();
                    handle_client(s, &mut guard);
                });
            }
            Err(_) => continue,
        }
    }
}
