// electron microbench:
// 1. Measures raw sustained DRAM read bandwidth on this machine (AVX2 across 2T and 8T).
// 2. Compares `5-trit` (1.60 bpw, packed ternary inspiration) vs `I2_S` (2.00 bpw) on real
//    BitNet matrices (`blk.0.ffn_gate.weight` and `blk.0.ffn_down.weight`).
// Usage: trit5_bench <bitnet.gguf>

use std::path::PathBuf;
use std::time::Instant;

fn stream_gbps(pool: &electron::pool::ThreadPool, buf: &[u8], iters: usize) -> f64 {
    let n_chunks = buf.len() / 64;
    let p_u = buf.as_ptr() as usize;
    let t0 = Instant::now();
    let total_sink = std::sync::atomic::AtomicU64::new(0);
    for _ in 0..iters {
        pool.parallel_for(n_chunks, &|c0, c1| {
            let ptr = p_u as *const u64;
            let mut acc = 0u64;
            let mut i = c0 * 8;
            let end = c1 * 8;
            while i < end {
                acc = acc.wrapping_add(unsafe { *ptr.add(i) });
                i += 8;
            }
            total_sink.fetch_add(acc, std::sync::atomic::Ordering::Relaxed);
        });
    }
    let dt = t0.elapsed().as_secs_f64();
    std::hint::black_box(total_sink.load(std::sync::atomic::Ordering::Relaxed));
    (buf.len() as f64 * iters as f64) / dt / 1e9
}

fn bench_matrix(pool: &electron::pool::ThreadPool, g: &electron::gguf::Gguf, name: &str, iters: usize) {
    let (info, raw) = g.tensor_bytes(name).expect("tensor missing");
    let cols = info.shape[0] as usize;
    let rows = info.shape[1] as usize;
    let (packed5, stride5) = electron::trit5::pack_i2s_to_5trit(raw, rows, cols);
    let i2s_mb = (rows * cols / 4) as f64 / 1e6;
    let t5_mb = packed5.len() as f64 / 1e6;

    let qx: Vec<i8> = (0..cols).map(|i| ((i * 13 % 255) as i32 - 127) as i8).collect();
    let mut y5 = vec![0.0f32; rows];

    // Warmup
    let p_u = packed5.as_ptr() as usize;
    let q_u = qx.as_ptr() as usize;
    let y_u = y5.as_mut_ptr() as usize;
    pool.parallel_for(rows, &|r0, r1| {
        let p = unsafe { std::slice::from_raw_parts(p_u as *const u8, packed5.len()) };
        let q = unsafe { std::slice::from_raw_parts(q_u as *const i8, cols) };
        let y = unsafe { std::slice::from_raw_parts_mut(y_u as *mut f32, rows) };
        electron::trit5::matvec_5trit_4row_i8(p, stride5, r0, r1, q, 1.0, y);
    });

    let t0 = Instant::now();
    for _ in 0..iters {
        pool.parallel_for(rows, &|r0, r1| {
            let p = unsafe { std::slice::from_raw_parts(p_u as *const u8, packed5.len()) };
            let q = unsafe { std::slice::from_raw_parts(q_u as *const i8, cols) };
            let y = unsafe { std::slice::from_raw_parts_mut(y_u as *mut f32, rows) };
            electron::trit5::matvec_5trit_4row_i8(p, stride5, r0, r1, q, 1.0, y);
        });
    }
    let dt5 = t0.elapsed().as_secs_f64() / iters as f64;
    let gbps5 = (packed5.len() as f64) / dt5 / 1e9;
    println!(
        "{name} ({rows}x{cols}): i2s={i2s_mb:.2} MB | 5trit={t5_mb:.2} MB (-{:.1}%) | 5trit_ms={:.3} ({gbps5:.2} GB/s)",
        (1.0 - t5_mb / i2s_mb) * 100.0,
        dt5 * 1e3
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = PathBuf::from(
        args.get(1)
            .cloned()
            .unwrap_or_else(|| std::env::var("ELECTRON_BITNET_GGUF").expect("pass <bitnet.gguf> or set ELECTRON_BITNET_GGUF")),
    );

    // 1. Measure raw DRAM read ceiling on 2T and 8T
    let buf = vec![0xA5u8; 256 * 1024 * 1024];
    let p2 = electron::pool::ThreadPool::new(2);
    let p8 = electron::pool::ThreadPool::new(8);
    let g2 = stream_gbps(&p2, &buf, 6);
    let g8 = stream_gbps(&p8, &buf, 6);
    println!("DRAM STREAM (256 MB buffer, 6 iters): 2T = {g2:.2} GB/s | 8T = {g8:.2} GB/s");
    println!(
        "Theoretical tok/s @ 8T ({g8:.2} GB/s): F16(1.15GB)={:.1} | Q8(0.825GB)={:.1} | Q4(0.661GB)={:.1} | 5trit+Q4(0.562GB)={:.1}",
        g8 / 1.153, g8 / 0.825, g8 / 0.661, g8 / 0.562
    );

    // 2. Real BitNet matrix comparison (5-trit scalar 4-row)
    let g = electron::gguf::Gguf::open(&path).expect("open failed");
    bench_matrix(&p8, &g, "blk.0.ffn_gate.weight", 30);
    bench_matrix(&p8, &g, "blk.0.ffn_down.weight", 30);
}
