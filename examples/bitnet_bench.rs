// BitNet bench: scalar ternary forward greedy decode.
// Usage: bitnet_bench <model.gguf> [n_new] [prompt]

use std::path::PathBuf;
use std::time::Instant;

fn argmax3(logits: &[f32], tok: &electron::bitnet::BitNetTokenizer) -> String {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.select_nth_unstable_by(2, |a, b| logits[*b].partial_cmp(&logits[*a]).unwrap());
    idx[..3]
        .iter()
        .map(|&i| format!("{}({:.3})", tok.decode(&[i as u32]).escape_debug(), logits[i]))
        .collect::<Vec<_>>()
        .join(" ")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let pld = args.iter().any(|a| a == "--pld")
        || std::env::var("ELECTRON_PLD").map(|v| v == "1").unwrap_or(false);
    let pos_args: Vec<&String> = args.iter().skip(1).filter(|a| *a != "--pld").collect();
    let path = PathBuf::from(pos_args.first().map(|s| s.as_str()).unwrap_or_else(|| {
        Box::leak(std::env::var("ELECTRON_BITNET_GGUF").expect("pass <model.gguf> or set ELECTRON_BITNET_GGUF").into_boxed_str())
    }));
    let n_new: usize = pos_args.get(1).and_then(|s| s.parse().ok()).unwrap_or(8);
    let prompt = pos_args.get(2).map(|s| (*s).clone()).unwrap_or_else(|| "The capital of France is".to_string());

    let t0 = Instant::now();
    let model = electron::bitnet::BitNetModel::load(&path).expect("load failed");
    println!("loaded in {:.2}s cfg={:?} pld={pld}", t0.elapsed().as_secs_f64(), model.cfg);
    let ids = model.tokenizer.encode(&prompt);
    println!("prompt ids={ids:?}");
    println!("roundtrip={:?}", model.tokenizer.decode(&ids));

    let mut kv = electron::bitnet::BitNetKv::new(model.cfg.n_layers, 1024, model.cfg.n_kv_head * model.cfg.head_dim);
    let logits = if ids.len() >= 4 && model.supports_batched_prefill() {
        let tp = Instant::now();
        let l = model.forward_prompt_batched(&mut kv, &ids, 0).expect("prefill batched failed");
        println!("prefill batched {} toks in {:.2}s", ids.len(), tp.elapsed().as_secs_f64());
        l
    } else {
        let mut l = Vec::new();
        for (pos, &tok) in ids.iter().enumerate() {
            l = model.forward_token(&mut kv, tok, pos).expect("prefill forward failed");
        }
        l
    };
    println!("top3 after prompt: {}", argmax3(&logits, &model.tokenizer));

    let pick_max = |lg: &[f32]| -> u32 {
        lg.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    };

    let mut out: Vec<u32> = Vec::new();
    let mut history = ids.clone();
    let mut next = pick_max(&logits);
    let mut cur_pos = ids.len();
    let mut pld_drafted = 0usize;
    let mut pld_accepted = 0usize;
    let mut batch_scratch = electron::bitnet::BitNetBatchScratch::new();
    let tg = Instant::now();
    while out.len() < n_new {
        out.push(next);
        history.push(next);
        if out.len() >= n_new {
            break;
        }
        let draft = if pld {
            electron::bitnet::pld_draft_tokens(&history, (n_new - out.len()).min(4))
        } else {
            Vec::new()
        };
        if draft.is_empty() {
            let l = model.forward_token(&mut kv, next, cur_pos).expect("decode forward failed");
            cur_pos += 1;
            next = pick_max(&l);
        } else {
            let mut batch = Vec::with_capacity(1 + draft.len());
            batch.push(next);
            batch.extend_from_slice(&draft);
            let vocab = model.cfg.vocab;
            let all_l = model
                .forward_verify_batch_with_scratch(&mut kv, &batch, cur_pos, &mut batch_scratch)
                .expect("verify batch failed");
            pld_drafted += draft.len();
            let mut accepted = 0usize;
            for i in 0..draft.len() {
                let v = pick_max(&all_l[i * vocab..(i + 1) * vocab]);
                if v == draft[i] && out.len() < n_new {
                    out.push(v);
                    history.push(v);
                    accepted += 1;
                    pld_accepted += 1;
                } else {
                    next = v;
                    break;
                }
            }
            if accepted == draft.len() {
                let k = draft.len();
                next = pick_max(&all_l[k * vocab..(k + 1) * vocab]);
            }
            cur_pos += 1 + accepted;
        }
    }
    let dt = tg.elapsed().as_secs_f64();
    println!(
        "generated {} tokens in {:.2}s ({:.2} tok/s) pld_accepted={pld_accepted}/{pld_drafted}",
        out.len(),
        dt,
        out.len() as f64 / dt
    );
    println!("---\n{}\n---", model.tokenizer.decode(&out));
}
