// BitNet check check: open a BitNet I2_S GGUF, census tensor types,
// dequantize one real ternary tensor, print scale/counts/first values.
// Usage: bitnet_info <model.gguf> [tensor-name]

use std::collections::BTreeMap;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = PathBuf::from(args.get(1).cloned().unwrap_or_else(|| {
        std::env::var("ELECTRON_BITNET_GGUF").expect("pass <model.gguf> or set ELECTRON_BITNET_GGUF")
    }));
    let name = args.get(2).map(|s| s.as_str()).unwrap_or("blk.0.attn_k.weight");
    let t0 = std::time::Instant::now();
    let g = electron::gguf::Gguf::open(&path).expect("open failed");
    println!("opened {:?} in {:.1} ms", path.file_name().unwrap(), t0.elapsed().as_secs_f64() * 1e3);
    println!("version: GGUF v{}", g.version);
    println!("tensors: {}", g.tensors.len());
    for k in ["general.architecture", "general.name", "tokenizer.ggml.model"] {
        if let Some(v) = g.metadata.get_str(k) {
            println!("  {k} = {v}");
        }
    }
    let mut census: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    for t in g.tensors.values() {
        let key = format!("{:?}", t.ty);
        let e = census.entry(key).or_default();
        e.0 += 1;
        e.1 += t.stored_bytes().unwrap_or(0);
    }
    println!("tensor types:");
    for (ty, (n, bytes)) in &census {
        println!("  {:<8} x{:>3}  {:>9.1} MB", ty, n, *bytes as f64 / 1048576.0);
    }
    let (info, bytes) = g.tensor_bytes(name).expect("tensor_bytes failed");
    println!("tensor={name} type={:?} elems={} stored_bytes={}", info.ty, info.n_elems(), bytes.len());
    let mut dst = vec![0f32; info.n_elems() as usize];
    let scale = electron::gguf::dequant_i2s(bytes, &mut dst).expect("dequant failed");
    let neg = dst.iter().filter(|v| **v < 0.0).count();
    let zero = dst.iter().filter(|v| **v == 0.0).count();
    let pos = dst.iter().filter(|v| **v > 0.0).count();
    let sum: f64 = dst.iter().map(|v| *v as f64).sum();
    let first: Vec<String> = dst[..12].iter().map(|v| format!("{v:.6}")).collect();
    println!("scale={scale:.6} neg={neg} zero={zero} pos={pos} sum={sum:.6}");
    println!("first12={}", first.join(" "));
}
