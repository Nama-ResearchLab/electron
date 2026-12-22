//! Standard Global Benchmark Suite for electron (`PP512`, `TG128`, `WikiText-2 PPL`).
//!
//! Usage:
//!   electron_bench --model <model.gguf|elp4> [--threads 4] [--kv q8|fp32]
//!                [--pp 512] [--tg 128] [--trials 3]
//!                [--ppl <corpus.txt> --ppl-ctx 512 --ppl-stride 256 --ppl-chunks 4]
//!                [--abft] [--pld]

use electron::bitnet::{pld_draft_tokens, BitNetBatchScratch, BitNetKv, BitNetModel};
use electron::gemma3::{
    eval_window_nll, forward_prompt_batched, forward_token_fast, log_softmax_nll, ExecMode,
    Gemma3Model, InjectFaultKind, ScratchBuffers,
};
use electron::gguf::Gguf;
use electron::kv::KvCacheMode;
use electron::pool::ThreadPool;
use electron::qwen2::{
    eval_window_nll_qwen2, forward_prompt_qwen2_batched, forward_token_qwen2, Qwen2Model,
    Qwen2Scratch,
};
use electron::simd::has_avx2_fma;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const BENCH_PROSE: &str = "In computer architecture, memory bandwidth often determines the throughput of autoregressive language model decoding, whereas prompt prefill operates in a compute-bound matrix-matrix regime. Efficient CPU inference engines pack quantized weights into cache-friendly tiles, fuse normalization and projection barriers, and reuse key-value caches across multi-turn sessions. ";

enum Arch {
    Gemma3,
    Qwen2,
    BitNet,
}

fn detect_arch(path: &Path) -> Arch {
    let is_elp4 = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("elp4"))
        .unwrap_or(false);
    if is_elp4 {
        return Arch::Gemma3;
    }
    let arch = Gguf::open(path)
        .ok()
        .and_then(|g| g.metadata.get_str("general.architecture").map(|s| s.to_string()));
    match arch.as_deref() {
        Some("qwen2") => Arch::Qwen2,
        Some("bitnet-b1.58") => Arch::BitNet,
        _ => Arch::Gemma3,
    }
}

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn stats(vals: &[f64]) -> (f64, f64, f64, f64, f64) {
    let n = vals.len().max(1) as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = if vals.len() > 1 {
        vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50 = s[s.len() / 2];
    (mean, var.sqrt(), p50, s[0], s[s.len() - 1])
}

fn make_exact_prompt_ids(mut unit: Vec<usize>, target_len: usize) -> Vec<usize> {
    if unit.is_empty() {
        unit.push(10);
    }
    let mut out = Vec::with_capacity(target_len);
    while out.len() < target_len {
        let take = (target_len - out.len()).min(unit.len());
        out.extend_from_slice(&unit[..take]);
    }
    out
}

fn load_ids_file(path: &Path) -> Vec<usize> {
    let raw = fs::read_to_string(path).expect("read ppl ids file");
    raw.split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().expect("valid token id"))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model_path: Option<PathBuf> = None;
    let mut threads: usize = 4;
    let mut kv_q8 = true;
    let mut pp_len: usize = 512;
    let mut tg_len: usize = 128;
    let mut trials: usize = 3;
    let mut abft = false;
    let mut pld = false;
    let mut ppl_path: Option<PathBuf> = None;
    let mut ppl_ids_path: Option<PathBuf> = None;
    let mut ppl_ctx: usize = 512;
    let mut ppl_stride: usize = 512;
    let mut ppl_first: Option<usize> = None;
    let mut ppl_chunks: usize = 4;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => { model_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--kv" if i + 1 < args.len() => { kv_q8 = args[i + 1] == "q8"; i += 2; }
            "--pp" if i + 1 < args.len() => { pp_len = args[i + 1].parse().unwrap_or(512); i += 2; }
            "--tg" if i + 1 < args.len() => { tg_len = args[i + 1].parse().unwrap_or(128); i += 2; }
            "--trials" if i + 1 < args.len() => { trials = args[i + 1].parse().unwrap_or(3).max(1); i += 2; }
            "--abft" => { abft = true; i += 1; }
            "--pld" => { pld = true; i += 1; }
            "--ppl" if i + 1 < args.len() => { ppl_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--ppl-ids" if i + 1 < args.len() => { ppl_ids_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--ppl-ctx" if i + 1 < args.len() => { ppl_ctx = args[i + 1].parse().unwrap_or(512); i += 2; }
            "--ppl-stride" if i + 1 < args.len() => { ppl_stride = args[i + 1].parse().unwrap_or(512); i += 2; }
            "--ppl-first" if i + 1 < args.len() => { ppl_first = Some(args[i + 1].parse().unwrap_or(255)); i += 2; }
            "--ppl-chunks" if i + 1 < args.len() => { ppl_chunks = args[i + 1].parse().unwrap_or(4); i += 2; }
            other => {
                if model_path.is_none() && !other.starts_with('-') {
                    model_path = Some(PathBuf::from(other));
                }
                i += 1;
            }
        }
    }

    let model_path = model_path.unwrap_or_else(|| {
        eprintln!("usage: electron_bench --model <path> [--threads 4] [--pp 512] [--tg 128] [--trials 3] [--ppl <txt>]");
        std::process::exit(2);
    });
    std::env::set_var("ELECTRON_THREADS", threads.to_string());
    let avx2 = has_avx2_fma();
    let kv_mode = if kv_q8 { KvCacheMode::Q8 } else { KvCacheMode::Fp32 };
    let arch = detect_arch(&model_path);

    let mut pp_tps = Vec::with_capacity(trials);
    let mut tg_tps = Vec::with_capacity(trials);
    let mut ppl_val: Option<f64> = None;
    let mut ppl_scored: usize = 0;
    let mut ppl_secs: f64 = 0.0;
    let load_ms: f64;
    let arch_name: &str;

    match arch {
        Arch::Gemma3 => {
            arch_name = "gemma3";
            let t_load = Instant::now();
            let model = Gemma3Model::load(&model_path, abft).expect("load gemma3 model");
            load_ms = t_load.elapsed().as_secs_f64() * 1e3;
            let pool = ThreadPool::new(threads);
            let is_elp4 = model_path.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("elp4")).unwrap_or(false);
            let mode = if is_elp4 {
                ExecMode::Base4Abft
            } else if abft {
                ExecMode::Q8W8A8FusedAbft
            } else {
                ExecMode::Q8W8A8Raw
            };
            let mut unit = vec![2usize];
            unit.extend(model.encode_text_dp(BENCH_PROSE));
            let pp_ids = make_exact_prompt_ids(unit, pp_len);
            let tg_seed = vec![2usize, 818, 5279, 529, 7001, 563];

            // Warmup (discarded)
            {
                let mut kv = model.new_kv(pp_len.max(tg_len + 16) + 16, kv_mode);
                let mut sb = ScratchBuffers::new(&model.cfg);
                let _ = forward_prompt_batched(&model, &mut kv, &mut sb, &pool, avx2, &tg_seed, 0, mode, true, true);
                let mut tok = argmax(&sb.logits);
                for s in 0..4 {
                    let _ = forward_token_fast(&model, &mut kv, &mut sb, &pool, avx2, tok, tg_seed.len() + s, mode, None, InjectFaultKind::None, true);
                    tok = argmax(&sb.logits);
                }
            }

            if pp_len > 0 {
                for _ in 0..trials {
                    let mut kv = model.new_kv(pp_len + 16, kv_mode);
                    let mut sb = ScratchBuffers::new(&model.cfg);
                    let t0 = Instant::now();
                    let _ = forward_prompt_batched(&model, &mut kv, &mut sb, &pool, avx2, &pp_ids, 0, mode, true, true);
                    let dt = t0.elapsed().as_secs_f64();
                    pp_tps.push(pp_len as f64 / dt.max(1e-9));
                }
            }
            if tg_len > 0 {
                for _ in 0..trials {
                    let mut kv = model.new_kv(tg_seed.len() + tg_len + 16, kv_mode);
                    let mut sb = ScratchBuffers::new(&model.cfg);
                    let _ = forward_prompt_batched(&model, &mut kv, &mut sb, &pool, avx2, &tg_seed, 0, mode, true, true);
                    let mut next = argmax(&sb.logits);
                    let t0 = Instant::now();
                    for s in 0..tg_len {
                        let pos = tg_seed.len() + s;
                        let _ = forward_token_fast(&model, &mut kv, &mut sb, &pool, avx2, next, pos, mode, None, InjectFaultKind::None, true);
                        next = argmax(&sb.logits);
                    }
                    let dt = t0.elapsed().as_secs_f64();
                    tg_tps.push(tg_len as f64 / dt.max(1e-9));
                }
            }
            if ppl_path.is_some() || ppl_ids_path.is_some() {
                let tokens = if let Some(ref ip) = ppl_ids_path {
                    load_ids_file(ip)
                } else {
                    let text = fs::read_to_string(ppl_path.as_ref().unwrap()).expect("read ppl corpus");
                    let mut t = vec![2usize];
                    t.extend(model.encode_text_dp(&text));
                    t
                };
                let tp = Instant::now();
                let mut nll_sum = 0.0f64;
                let mut start = 0usize;
                for c in 0..ppl_chunks {
                    if start + 4 >= tokens.len() { break; }
                    let end = (start + ppl_ctx).min(tokens.len());
                    let default_first = if ppl_stride >= ppl_ctx { (ppl_ctx / 2).saturating_sub(1) } else { ppl_ctx.saturating_sub(ppl_stride).saturating_sub(1) };
                    let score_from = ppl_first.unwrap_or(default_first).min(end - start - 2);
                    let mut kv = model.new_kv(end - start + 8, kv_mode);
                    let mut sb = ScratchBuffers::new(&model.cfg);
                    let (nll, n) = eval_window_nll(&model, &mut kv, &mut sb, &pool, avx2, &tokens[start..end], score_from, mode);
                    nll_sum += nll;
                    ppl_scored += n;
                    eprintln!("[PPL chunk {}/{}] scored={} running_ppl={:.4}", c + 1, ppl_chunks, ppl_scored, (nll_sum / ppl_scored.max(1) as f64).exp());
                    if end == tokens.len() { break; }
                    start += ppl_stride;
                }
                ppl_secs = tp.elapsed().as_secs_f64();
                if ppl_scored > 0 {
                    ppl_val = Some((nll_sum / ppl_scored as f64).exp());
                }
            }
        }
        Arch::Qwen2 => {
            arch_name = "qwen2";
            let t_load = Instant::now();
            let model = Qwen2Model::load(&model_path).expect("load qwen2 model");
            load_ms = t_load.elapsed().as_secs_f64() * 1e3;
            let pool = ThreadPool::new(threads);
            let unit: Vec<usize> = model.tokenizer.encode(BENCH_PROSE).into_iter().map(|t| t as usize).collect();
            let pp_ids = make_exact_prompt_ids(unit, pp_len);
            let tg_seed: Vec<usize> = model.tokenizer.encode("The capital of France is").into_iter().map(|t| t as usize).collect();

            // Warmup
            {
                let mut kv = model.new_kv(pp_len.max(tg_len + 32) + 16, kv_mode);
                let mut sb = Qwen2Scratch::new(&model.cfg, kv.max_ctx);
                forward_prompt_qwen2_batched(&model, &mut kv, &mut sb, &pool, avx2, &tg_seed, 0, true);
                let mut tok = argmax(&sb.logits);
                for s in 0..4 {
                    forward_token_qwen2(&model, &mut kv, &mut sb, &pool, avx2, tok, tg_seed.len() + s, true);
                    tok = argmax(&sb.logits);
                }
            }
            if pp_len > 0 {
                for _ in 0..trials {
                    let mut kv = model.new_kv(pp_len + 16, kv_mode);
                    let mut sb = Qwen2Scratch::new(&model.cfg, kv.max_ctx);
                    let t0 = Instant::now();
                    forward_prompt_qwen2_batched(&model, &mut kv, &mut sb, &pool, avx2, &pp_ids, 0, true);
                    let dt = t0.elapsed().as_secs_f64();
                    pp_tps.push(pp_len as f64 / dt.max(1e-9));
                }
            }
            if tg_len > 0 {
                for _ in 0..trials {
                    let mut kv = model.new_kv(tg_seed.len() + tg_len + 16, kv_mode);
                    let mut sb = Qwen2Scratch::new(&model.cfg, kv.max_ctx);
                    forward_prompt_qwen2_batched(&model, &mut kv, &mut sb, &pool, avx2, &tg_seed, 0, true);
                    let mut next = argmax(&sb.logits);
                    let t0 = Instant::now();
                    for s in 0..tg_len {
                        forward_token_qwen2(&model, &mut kv, &mut sb, &pool, avx2, next, tg_seed.len() + s, true);
                        next = argmax(&sb.logits);
                    }
                    let dt = t0.elapsed().as_secs_f64();
                    tg_tps.push(tg_len as f64 / dt.max(1e-9));
                }
            }
            if ppl_path.is_some() || ppl_ids_path.is_some() {
                let tokens: Vec<usize> = if let Some(ref ip) = ppl_ids_path {
                    load_ids_file(ip)
                } else {
                    let text = fs::read_to_string(ppl_path.as_ref().unwrap()).expect("read ppl corpus");
                    model.tokenizer.encode(&text).into_iter().map(|t| t as usize).collect()
                };
                let tp = Instant::now();
                let mut nll_sum = 0.0f64;
                let mut start = 0usize;
                for c in 0..ppl_chunks {
                    if start + 4 >= tokens.len() { break; }
                    let end = (start + ppl_ctx).min(tokens.len());
                    let default_first = if ppl_stride >= ppl_ctx { (ppl_ctx / 2).saturating_sub(1) } else { ppl_ctx.saturating_sub(ppl_stride).saturating_sub(1) };
                    let score_from = ppl_first.unwrap_or(default_first).min(end - start - 2);
                    let mut kv = model.new_kv(end - start + 8, kv_mode);
                    let mut sb = Qwen2Scratch::new(&model.cfg, kv.max_ctx);
                    let (nll, n) = eval_window_nll_qwen2(&model, &mut kv, &mut sb, &pool, avx2, &tokens[start..end], score_from);
                    nll_sum += nll;
                    ppl_scored += n;
                    eprintln!("[PPL chunk {}/{}] scored={} running_ppl={:.4}", c + 1, ppl_chunks, ppl_scored, (nll_sum / ppl_scored.max(1) as f64).exp());
                    if end == tokens.len() { break; }
                    start += ppl_stride;
                }
                ppl_secs = tp.elapsed().as_secs_f64();
                if ppl_scored > 0 {
                    ppl_val = Some((nll_sum / ppl_scored as f64).exp());
                }
            }
        }
        Arch::BitNet => {
            arch_name = "bitnet-b1.58";
            let t_load = Instant::now();
            let model = BitNetModel::load(&model_path).expect("load bitnet model");
            load_ms = t_load.elapsed().as_secs_f64() * 1e3;
            let kv_dim = model.cfg.n_kv_head * model.cfg.head_dim;
            let unit: Vec<usize> = model.tokenizer.encode(BENCH_PROSE).into_iter().map(|t| t as usize).collect();
            let pp_ids: Vec<u32> = make_exact_prompt_ids(unit, pp_len).into_iter().map(|t| t as u32).collect();
            let tg_seed = model.tokenizer.encode("The capital of France is");

            // Warmup
            {
                let mut kv = BitNetKv::new(model.cfg.n_layers, pp_len.max(tg_len + 32) + 16, kv_dim);
                let l = model.forward_prompt_batched(&mut kv, &tg_seed, 0).expect("warm prefill");
                let mut tok = argmax(&l) as u32;
                for s in 0..4 {
                    let l = model.forward_token(&mut kv, tok, tg_seed.len() + s).expect("warm dec");
                    tok = argmax(&l) as u32;
                }
            }
            if pp_len > 0 {
                for _ in 0..trials {
                    let mut kv = BitNetKv::new(model.cfg.n_layers, pp_len + 16, kv_dim);
                    let t0 = Instant::now();
                    let _ = model.forward_prompt_batched(&mut kv, &pp_ids, 0).expect("pp");
                    let dt = t0.elapsed().as_secs_f64();
                    pp_tps.push(pp_len as f64 / dt.max(1e-9));
                }
            }
            if tg_len > 0 {
                let mut batch_scratch = BitNetBatchScratch::new();
                for _ in 0..trials {
                    let mut kv = BitNetKv::new(model.cfg.n_layers, tg_seed.len() + tg_len + 16, kv_dim);
                    let l = model.forward_prompt_batched(&mut kv, &tg_seed, 0).expect("tg prefill");
                    let mut history = tg_seed.clone();
                    let mut next = argmax(&l) as u32;
                    let mut produced = 0usize;
                    let mut cur_pos = tg_seed.len();
                    let t0 = Instant::now();
                    while produced < tg_len {
                        produced += 1;
                        history.push(next);
                        if produced >= tg_len {
                            break;
                        }
                        let draft = if pld {
                            pld_draft_tokens(&history, (tg_len - produced).min(4))
                        } else {
                            Vec::new()
                        };
                        if draft.is_empty() {
                            let l = model.forward_token(&mut kv, next, cur_pos).expect("tg dec");
                            cur_pos += 1;
                            next = argmax(&l) as u32;
                        } else {
                            let mut batch = Vec::with_capacity(1 + draft.len());
                            batch.push(next);
                            batch.extend_from_slice(&draft);
                            let vocab = model.cfg.vocab;
                            let all_l = model.forward_verify_batch_with_scratch(&mut kv, &batch, cur_pos, &mut batch_scratch).expect("verify");
                            let mut acc = 0usize;
                            for j in 0..draft.len() {
                                let v = argmax(&all_l[j * vocab..(j + 1) * vocab]) as u32;
                                if v == draft[j] && produced < tg_len {
                                    produced += 1;
                                    history.push(v);
                                    acc += 1;
                                } else {
                                    next = v;
                                    break;
                                }
                            }
                            if acc == draft.len() {
                                let k = draft.len();
                                next = argmax(&all_l[k * vocab..(k + 1) * vocab]) as u32;
                            }
                            cur_pos += 1 + acc;
                        }
                    }
                    let dt = t0.elapsed().as_secs_f64();
                    tg_tps.push(tg_len as f64 / dt.max(1e-9));
                }
            }
            if ppl_path.is_some() || ppl_ids_path.is_some() {
                let tokens: Vec<u32> = if let Some(ref ip) = ppl_ids_path {
                    load_ids_file(ip).into_iter().map(|t| t as u32).collect()
                } else {
                    let text = fs::read_to_string(ppl_path.as_ref().unwrap()).expect("read ppl corpus");
                    model.tokenizer.encode(&text)
                };
                let tp = Instant::now();
                let mut nll_sum = 0.0f64;
                let mut start = 0usize;
                let mut bs = BitNetBatchScratch::new();
                let vocab = model.cfg.vocab;
                for c in 0..ppl_chunks {
                    if start + 4 >= tokens.len() { break; }
                    let end = (start + ppl_ctx).min(tokens.len());
                    let win = &tokens[start..end];
                    let default_first = if ppl_stride >= ppl_ctx { (ppl_ctx / 2).saturating_sub(1) } else { ppl_ctx.saturating_sub(ppl_stride).saturating_sub(1) };
                    let score_from = ppl_first.unwrap_or(default_first).min(win.len() - 2);
                    let mut kv = BitNetKv::new(model.cfg.n_layers, win.len() + 8, kv_dim);
                    let mut pos = 0usize;
                    if score_from > 0 {
                        let _ = model.forward_prompt_batched(&mut kv, &win[..score_from], 0).expect("ppl prefix");
                        pos = score_from;
                    }
                    while pos + 1 < win.len() {
                        let take = (win.len() - 1 - pos).min(32);
                        let all_l = model.forward_verify_batch_with_scratch(&mut kv, &win[pos..pos + take], pos, &mut bs).expect("ppl batch");
                        for j in 0..take {
                            nll_sum += log_softmax_nll(&all_l[j * vocab..(j + 1) * vocab], win[pos + j + 1] as usize);
                            ppl_scored += 1;
                        }
                        pos += take;
                    }
                    eprintln!("[PPL chunk {}/{}] scored={} running_ppl={:.4}", c + 1, ppl_chunks, ppl_scored, (nll_sum / ppl_scored.max(1) as f64).exp());
                    if end == tokens.len() { break; }
                    start += ppl_stride;
                }
                ppl_secs = tp.elapsed().as_secs_f64();
                if ppl_scored > 0 {
                    ppl_val = Some((nll_sum / ppl_scored as f64).exp());
                }
            }
        }
    }

    let (pp_mean, pp_std, pp_p50, pp_min, pp_max) = if pp_tps.is_empty() { (0.0, 0.0, 0.0, 0.0, 0.0) } else { stats(&pp_tps) };
    let (tg_mean, tg_std, tg_p50, tg_min, tg_max) = if tg_tps.is_empty() { (0.0, 0.0, 0.0, 0.0, 0.0) } else { stats(&tg_tps) };
    println!(
        "{}",
        serde_json::json!({
            "status": "ok",
            "arch": arch_name,
            "model": model_path.display().to_string(),
            "threads": threads,
            "avx2": avx2,
            "kv": if kv_q8 { "q8" } else { "fp32" },
            "load_ms": (load_ms * 100.0).round() / 100.0,
            "pp_len": pp_len,
            "pp_tok_s": (pp_mean * 100.0).round() / 100.0,
            "pp_std": (pp_std * 100.0).round() / 100.0,
            "pp_p50": (pp_p50 * 100.0).round() / 100.0,
            "pp_min": (pp_min * 100.0).round() / 100.0,
            "pp_max": (pp_max * 100.0).round() / 100.0,
            "tg_len": tg_len,
            "tg_tok_s": (tg_mean * 100.0).round() / 100.0,
            "tg_std": (tg_std * 100.0).round() / 100.0,
            "tg_p50": (tg_p50 * 100.0).round() / 100.0,
            "tg_min": (tg_min * 100.0).round() / 100.0,
            "tg_max": (tg_max * 100.0).round() / 100.0,
            "ppl": ppl_val.map(|v| (v * 10000.0).round() / 10000.0),
            "ppl_scored_tokens": ppl_scored,
            "ppl_secs": (ppl_secs * 100.0).round() / 100.0,
        })
    );
}
