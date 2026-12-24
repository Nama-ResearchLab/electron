//! electron v0.1.0 Multi-Trial Statistical Benchmark, Monte-Carlo ABFT Audit & Generator.

use electron::gemma3::{
    forward_prompt_batched, forward_token_fast, load_blockgate_plan, run_abft_montecarlo_faults,
    ExecMode, ForwardStats, Gemma3Model, InjectFaultKind, ScratchBuffers, BlockGateLayerPlan,
};
use electron::kv::KvCacheMode;
use electron::pool::ThreadPool;
use electron::simd::has_avx2_fma;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn resolve_env_path(env_key: &str) -> Option<PathBuf> {
    std::env::var(env_key).ok().map(PathBuf::from).filter(|p| p.exists())
}

fn default_q8_path() -> Option<PathBuf> {
    resolve_env_path("ELECTRON_Q8_GGUF")
}

fn default_p4_path() -> Option<PathBuf> {
    resolve_env_path("ELECTRON_ELP4")
}

fn default_gates_path() -> Option<PathBuf> {
    resolve_env_path("ELECTRON_BLOCK_GATES")
}

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap()
        .0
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

fn esc_json(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "'")
        .replace('\n', "\\n")
        .replace('\r', "")
}

fn stats_summary(vals: &[f64]) -> (f64, f64, f64, f64, f64) {
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = if vals.len() > 1 {
        vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    let std = var.sqrt();
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = s[s.len() / 2];
    (mean, std, p50, s[0], s[s.len() - 1])
}

fn run_generate_qwen2(model_path: &Path, threads: usize, tokens: usize, prompt: &str, kv_q8: bool) {
    let t_total = Instant::now();
    let model = electron::qwen2::Qwen2Model::load(model_path).expect("load qwen2 model");
    let pool = ThreadPool::new(threads);
    let avx2 = has_avx2_fma();
    let kv_mode = if kv_q8 { KvCacheMode::Q8 } else { KvCacheMode::Fp32 };
    let startup_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let mut prompt_ids: Vec<u32> = Vec::new();
    if let Some(im_start) = model.tokenizer.special_id("<|im_start|>") {
        let im_end = model.tokenizer.special_id("<|im_end|>").unwrap_or(model.tokenizer.eos);
        prompt_ids.push(im_start);
        prompt_ids.extend(model.tokenizer.encode("user\n"));
        prompt_ids.extend(model.tokenizer.encode(prompt));
        prompt_ids.push(im_end);
        prompt_ids.extend(model.tokenizer.encode("\n"));
        prompt_ids.push(im_start);
        prompt_ids.extend(model.tokenizer.encode("assistant\n"));
    } else {
        prompt_ids = model.tokenizer.encode(prompt);
    }
    let max_seq = (prompt_ids.len() + tokens + 8).min(model.cfg.n_ctx);
    let mut kv = model.new_kv(max_seq, kv_mode);
    let mut sb = electron::qwen2::Qwen2Scratch::new(&model.cfg, max_seq);

    let t_prefill = Instant::now();
    if prompt_ids.len() >= 4 {
        let prompt_usize: Vec<usize> = prompt_ids.iter().map(|&t| t as usize).collect();
        electron::qwen2::forward_prompt_qwen2_batched(
            &model, &mut kv, &mut sb, &pool, avx2, &prompt_usize, 0, true,
        );
    } else {
        for (pos, &tok) in prompt_ids.iter().enumerate() {
            electron::qwen2::forward_token_qwen2(
                &model, &mut kv, &mut sb, &pool, avx2, tok as usize, pos, pos + 1 == prompt_ids.len(),
            );
        }
    }
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    let im_end_id = model.tokenizer.special_id("<|im_end|>");
    let eot_id = model.tokenizer.special_id("<|endoftext|>");
    let mut next = argmax(&sb.logits);
    let mut gen_ids: Vec<u32> = Vec::with_capacity(tokens);
    let t_dec = Instant::now();
    for s in 0..tokens {
        if next == model.tokenizer.eos as usize
            || Some(next as u32) == im_end_id
            || Some(next as u32) == eot_id
        {
            break;
        }
        gen_ids.push(next as u32);
        let pos = prompt_ids.len() + s;
        if pos + 1 >= max_seq {
            break;
        }
        electron::qwen2::forward_token_qwen2(&model, &mut kv, &mut sb, &pool, avx2, next, pos, true);
        next = argmax(&sb.logits);
    }
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let total_wall_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let dec_tok_s = if dec_ms > 0.0 { (gen_ids.len() as f64) * 1000.0 / dec_ms } else { 0.0 };
    let text = model.tokenizer.decode(&gen_ids);
    println!(
        "{{\"status\":\"ok\",\"arch\":\"qwen2\",\"model\":\"{}\",\"threads\":{},\"avx2\":{},\"kv\":\"{}\",\"startup_ms\":{:.2},\"prefill_ms\":{:.2},\"gen_tokens\":{},\"decode_ms\":{:.2},\"wall_ms\":{:.2},\"tok_s\":{:.2},\"text\":\"{}\"}}",
        esc_json(&model_path.display().to_string()),
        threads, avx2, if kv_q8 { "q8" } else { "fp32" },
        startup_ms, prefill_ms, gen_ids.len(), dec_ms, total_wall_ms, dec_tok_s, esc_json(&text)
    );
}

fn run_generate(
    model_path: &Path,
    threads: usize,
    tokens: usize,
    prompt: &str,
    kv_q8: bool,
    abft: bool,
) {
    let is_elp4 = model_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("elp4"))
        .unwrap_or(false);
    if !is_elp4 {
        let arch = electron::gguf::Gguf::open(model_path)
            .ok()
            .and_then(|g| g.metadata.get_str("general.architecture").map(|s| s.to_string()));
        if arch.as_deref() == Some("qwen2") {
            run_generate_qwen2(model_path, threads, tokens, prompt, kv_q8);
            return;
        }
    }
    let t_total = Instant::now();
    let model = Gemma3Model::load(model_path, abft).expect("load model");
    let pool = ThreadPool::new(threads);
    let avx2 = has_avx2_fma();
    let kv_mode = if kv_q8 { KvCacheMode::Q8 } else { KvCacheMode::Fp32 };
    let mode = if is_elp4 {
        ExecMode::Base4Abft
    } else if abft {
        ExecMode::Q8W8A8FusedAbft
    } else {
        ExecMode::Q8W8A8Raw
    };
    let startup_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let mut prompt_ids = vec![2usize];
    prompt_ids.extend(model.encode_text_dp(prompt));
    let mut kv = model.new_kv((prompt_ids.len() + tokens + 8).min(model.cfg.n_ctx), kv_mode);
    let mut sb = ScratchBuffers::new(&model.cfg);

    let t_prefill = Instant::now();
    let mut abft_failed = 0usize;
    let mut abft_passed = 0usize;
    if prompt_ids.len() >= 4 {
        let _ = forward_prompt_batched(
            &model, &mut kv, &mut sb, &pool, avx2, &prompt_ids, 0, mode, true, true,
        );
    } else {
        for (pos, &tok) in prompt_ids.iter().enumerate() {
            let st = forward_token_fast(
                &model, &mut kv, &mut sb, &pool, avx2, tok, pos, mode, None,
                InjectFaultKind::None, pos + 1 == prompt_ids.len(),
            );
            abft_failed += st.abft_checks_failed;
            abft_passed += st.abft_checks_passed;
        }
    }
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    let mut next = argmax(&sb.logits);
    let mut gen_ids = Vec::with_capacity(tokens);
    let t_dec = Instant::now();
    for s in 0..tokens {
        gen_ids.push(next);
        if model.vocab.get(next).map(|t| t == "<end_of_turn>" || t == "<eos>").unwrap_or(false) {
            break;
        }
        let pos = prompt_ids.len() + s;
        if pos >= model.cfg.n_ctx {
            break;
        }
        let st = forward_token_fast(
            &model, &mut kv, &mut sb, &pool, avx2, next, pos, mode, None,
            InjectFaultKind::None, true,
        );
        abft_failed += st.abft_checks_failed;
        abft_passed += st.abft_checks_passed;
        next = argmax(&sb.logits);
    }
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    if std::env::var("ELECTRON_PROFILE").is_ok() {
        eprintln!("{}", electron::gemma3::decode_profile_report());
    }
    let total_wall_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let dec_tok_s = if dec_ms > 0.0 { (gen_ids.len() as f64) * 1000.0 / dec_ms } else { 0.0 };
    let text = model.decode_tokens(&gen_ids);
    println!(
        "{{\"status\":\"ok\",\"model\":\"{}\",\"threads\":{},\"avx2\":{},\"kv\":\"{}\",\"abft_passed\":{},\"abft_failed\":{},\"startup_ms\":{:.2},\"prefill_ms\":{:.2},\"gen_tokens\":{},\"decode_ms\":{:.2},\"wall_ms\":{:.2},\"tok_s\":{:.2},\"text\":\"{}\"}}",
        esc_json(&model_path.display().to_string()),
        threads, avx2, if kv_q8 { "q8" } else { "fp32" },
        abft_passed, abft_failed, startup_ms, prefill_ms, gen_ids.len(), dec_ms, total_wall_ms, dec_tok_s, esc_json(&text)
    );
    assert_eq!(abft_failed, 0, "unexpected ABFT failure");
}

fn run_bench() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out_dir = root.join("out");
    fs::create_dir_all(&out_dir).expect("create out_dir");

    let avx2 = has_avx2_fma();
    println!("[PHASE 1/4] electron v0.1.0 Multi-Trial (r=5, n=64 tok) Startup | AVX2+FMA={}...", avx2);
    let q8_path = default_q8_path().expect("set ELECTRON_Q8_GGUF to run --mode bench");
    let q8_model = Gemma3Model::load(&q8_path, true).expect("load q8 gguf");
    let p4_path = default_p4_path().expect("set ELECTRON_ELP4 to run --mode bench");
    let p4_model = Gemma3Model::load(&p4_path, true).expect("load elp4");
    let plan_safe = default_gates_path().and_then(|p| load_blockgate_plan(&p, "safe", q8_model.cfg.n_layers, 64).ok());

    let short_prompt = [2usize, 818, 5279, 529, 7001, 563]; // len = 6
    let mut long_prompt = Vec::with_capacity(128);
    for i in 0..128 {
        long_prompt.push(short_prompt[i % short_prompt.len()]);
    }

    let mut mf = File::create(out_dir.join("electron_metrics.jsonl")).unwrap();

    println!("[PHASE 2/4] Benchmarking 1T/4T + KV Fp32 vs Q8 (short pos=6 & long pos=128) + In-Reg P4_3 (r=5, n=64)...");
    let mut ref_4t_f32 = Vec::new();
    let mut ref_1t = Vec::new();

    struct BenchCfg<'a> {
        label: &'a str,
        model: &'a Gemma3Model,
        threads: usize,
        mode: ExecMode,
        kv_mode: KvCacheMode,
        prompt: &'a [usize],
        plan: Option<&'a [BlockGateLayerPlan]>,
    }

    let mut runs = vec![
        BenchCfg { label: "q8_avx2_f32_1T", model: &q8_model, threads: 1, mode: ExecMode::Q8Avx2F32, kv_mode: KvCacheMode::Fp32, prompt: &short_prompt, plan: None },
        BenchCfg { label: "q8_avx2_f32_4T", model: &q8_model, threads: 4, mode: ExecMode::Q8Avx2F32, kv_mode: KvCacheMode::Fp32, prompt: &short_prompt, plan: None },
        BenchCfg { label: "q8_w8a8_raw_4T", model: &q8_model, threads: 4, mode: ExecMode::Q8W8A8Raw, kv_mode: KvCacheMode::Fp32, prompt: &short_prompt, plan: None },
        BenchCfg { label: "q8_w8a8_fused_abft_kvfp32_4T", model: &q8_model, threads: 4, mode: ExecMode::Q8W8A8FusedAbft, kv_mode: KvCacheMode::Fp32, prompt: &short_prompt, plan: None },
        BenchCfg { label: "q8_w8a8_fused_abft_kvq8_4T", model: &q8_model, threads: 4, mode: ExecMode::Q8W8A8FusedAbft, kv_mode: KvCacheMode::Q8, prompt: &short_prompt, plan: None },
        BenchCfg { label: "q8_abft_ctx128_kvfp32_4T", model: &q8_model, threads: 4, mode: ExecMode::Q8W8A8FusedAbft, kv_mode: KvCacheMode::Fp32, prompt: &long_prompt, plan: None },
        BenchCfg { label: "q8_abft_ctx128_kvq8_4T", model: &q8_model, threads: 4, mode: ExecMode::Q8W8A8FusedAbft, kv_mode: KvCacheMode::Q8, prompt: &long_prompt, plan: None },
    ];
    if let Some(ref ps) = plan_safe {
        runs.push(BenchCfg { label: "blockgate_safe_avx2_4T", model: &q8_model, threads: 4, mode: ExecMode::BlockGateSparseAvx2, kv_mode: KvCacheMode::Fp32, prompt: &short_prompt, plan: Some(ps) });
    }
    runs.push(BenchCfg { label: "base4_p4_3_f32_4T", model: &p4_model, threads: 4, mode: ExecMode::Base4F32, kv_mode: KvCacheMode::Fp32, prompt: &short_prompt, plan: None });
    runs.push(BenchCfg { label: "base4_p4_3_abft_4T", model: &p4_model, threads: 4, mode: ExecMode::Base4Abft, kv_mode: KvCacheMode::Q8, prompt: &short_prompt, plan: None });
    runs.push(BenchCfg { label: "base4_p4_3_drop_4T", model: &p4_model, threads: 4, mode: ExecMode::Base4CoarseDrop, kv_mode: KvCacheMode::Q8, prompt: &short_prompt, plan: None });

    let n_trials = 5usize;
    let dec_tokens = 64usize;

    for r in runs {
        let pool = ThreadPool::new(r.threads);
        let mut tps_trials = Vec::with_capacity(n_trials);
        let first_lg;
        let mut sample_gen = Vec::new();
        let mut agg = ForwardStats::default();
        let mut kv_bytes_used = 0usize;
        let mut diff_1t = 0.0f32;

        // Warmup run (discarded so OS mmap page-ins don't bias Trial 1)
        {
            let mut kv_w = r.model.new_kv(256, r.kv_mode);
            let mut sb_w = ScratchBuffers::new(&r.model.cfg);
            for (pos, &tok) in r.prompt.iter().enumerate() {
                forward_token_fast(r.model, &mut kv_w, &mut sb_w, &pool, avx2, tok, pos, r.mode, r.plan, InjectFaultKind::None, pos + 1 == r.prompt.len());
            }
            first_lg = sb_w.logits.clone();
            if r.label == "q8_avx2_f32_1T" {
                ref_1t = first_lg.clone();
            }
            if r.label == "q8_avx2_f32_4T" {
                ref_4t_f32 = first_lg.clone();
            }
            if r.prompt.len() == short_prompt.len() {
                diff_1t = first_lg.iter().zip(ref_1t.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            }
        }

        for trial in 0..n_trials {
            let mut kv = r.model.new_kv(256, r.kv_mode);
            kv_bytes_used = kv.memory_bytes();
            let mut sb = ScratchBuffers::new(&r.model.cfg);
            for (pos, &tok) in r.prompt.iter().enumerate() {
                forward_token_fast(r.model, &mut kv, &mut sb, &pool, avx2, tok, pos, r.mode, r.plan, InjectFaultKind::None, pos + 1 == r.prompt.len());
            }
            let mut next = argmax(&sb.logits);
            let mut gen = vec![next];
            let t0 = Instant::now();
            for s in 1..dec_tokens {
                let pos = r.prompt.len() + s - 1;
                let st = forward_token_fast(r.model, &mut kv, &mut sb, &pool, avx2, next, pos, r.mode, r.plan, InjectFaultKind::None, true);
                if trial == 0 {
                    agg.abft_checks_passed += st.abft_checks_passed;
                }
                next = argmax(&sb.logits);
                gen.push(next);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let tok_s = (dec_tokens - 1) as f64 * 1000.0 / ms.max(1e-6);
            tps_trials.push(tok_s);
            if trial == 0 {
                sample_gen = gen[..12.min(gen.len())].to_vec();
            }
        }

        let (mean_tps, std_tps, p50_tps, min_tps, max_tps) = stats_summary(&tps_trials);
        let cos_4t = if r.prompt.len() != short_prompt.len() || ref_4t_f32.is_empty() {
            1.0
        } else {
            cosine(&first_lg, &ref_4t_f32)
        };
        let txt = r.model.decode_tokens(&sample_gen);
        println!(
            "  [{:28}] {:5.2} +- {:4.2} t/s (p50={:5.2}, [{:5.2}..{:5.2}]) | cos={:.5} | kv={:4}KB | text={:?}",
            r.label, mean_tps, std_tps, p50_tps, min_tps, max_tps, cos_4t, kv_bytes_used / 1024, txt
        );
        writeln!(
            mf,
            "{{\"mode\":\"{}\",\"threads\":{},\"ctx_prefill\":{},\"trials\":{},\"dec_tokens\":{},\"tok_s\":{:.3},\"std_tok_s\":{:.3},\"p50_tok_s\":{:.3},\"min_tok_s\":{:.3},\"max_tok_s\":{:.3},\"ms_per_tok\":{:.3},\"top1_id\":{},\"cos_vs_f32_4t\":{:.6},\"diff_1t\":{:.7},\"kv_bytes\":{},\"abft_passed\":{},\"text\":\"{}\"}}",
            r.label, r.threads, r.prompt.len(), n_trials, dec_tokens, mean_tps, std_tps, p50_tps, min_tps, max_tps,
            1000.0 / mean_tps.max(1e-6), sample_gen[0], cos_4t, diff_1t, kv_bytes_used, agg.abft_checks_passed, esc_json(&txt)
        ).unwrap();
    }

    println!("[PHASE 3/4] Running n=100 Monte-Carlo ABFT Fault Injection on Both Q8_0 and P4_3...");
    let pool4 = ThreadPool::new(4);
    let (q8_t, q8_h, q8_d) = run_abft_montecarlo_faults(&q8_model, &pool4, avx2, 100, 1001);
    let (p4_t, p4_h, p4_d) = run_abft_montecarlo_faults(&p4_model, &pool4, avx2, 100, 2002);
    println!("  [MC Q8_0] {}/{} random weight+f16 scale faults healed | max_drift={:.2e}", q8_h, q8_t, q8_d);
    println!("  [MC P4_3] {}/{} random weight+f16 scale faults healed | max_drift={:.2e}", p4_h, p4_t, p4_d);

    println!("[PHASE 4/4] Writing electron Audit Telemetry...");
    fs::write(
        out_dir.join("electron_samples.json"),
        format!(
            "{{\"avx2_fma\":{},\"scope_note\":\"Scale-Guarded i64 ABFT verifies matvec weight and f16 scale integrity; does not cover transient CPU ALU/activation flips.\",\"montecarlo_faults\":[{{\"format\":\"Q8_0\",\"trials\":{},\"healed\":{},\"max_drift\":{:.7}}},{{\"format\":\"P4_3\",\"trials\":{},\"healed\":{},\"max_drift\":{:.7}}}]}}\n",
            avx2, q8_t, q8_h, q8_d, p4_t, p4_h, p4_d
        ),
    ).unwrap();
}

fn print_usage() {
    eprintln!(
        "usage: electron --model <model.gguf|elp4> [--prompt <text>] [--tokens 64] [--threads 4] [--kv q8|fp32] [--no-abft]\n\
                electron update [--check] [--watch --interval 3600 --apply] [--git]\n\
                electron --mode bench  (requires ELECTRON_Q8_GGUF and ELECTRON_ELP4)"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("update") {
        std::process::exit(electron::updater::run_update_cli(&args[2..]));
    }
    if args.len() <= 1 || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        if args.len() <= 1 {
            std::process::exit(2);
        }
        return;
    }
    let mut mode = "generate".to_string();
    let mut model: Option<String> = std::env::var("ELECTRON_Q8_GGUF").ok();
    let mut threads = 4usize;
    let mut tokens = 64usize;
    let mut prompt = "The capital of France is".to_string();
    let mut kv_q8 = true;
    let mut abft = true;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" if i + 1 < args.len() => { mode = args[i + 1].clone(); i += 2; }
            "--model" if i + 1 < args.len() => { model = Some(args[i + 1].clone()); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--tokens" if i + 1 < args.len() => { tokens = args[i + 1].parse().unwrap_or(64); i += 2; }
            "--prompt" if i + 1 < args.len() => { prompt = args[i + 1].clone(); i += 2; }
            "--kv" if i + 1 < args.len() => { kv_q8 = args[i + 1] == "q8"; i += 2; }
            "--no-abft" => { abft = false; i += 1; }
            other if !other.starts_with('-') && model.is_none() => {
                model = Some(other.to_string());
                i += 1;
            }
            _ => { i += 1; }
        }
    }
    if mode == "bench" {
        run_bench();
        return;
    }
    let Some(model_path) = model else {
        print_usage();
        std::process::exit(2);
    };
    run_generate(Path::new(&model_path), threads, tokens, &prompt, kv_q8, abft);
}
