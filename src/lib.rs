//! electron (`0.1.0`): Zero-dependency pure-Rust CPU inference engine.
//!
//! Features:
//! - Zero-copy `memmap2` GGUF v3 & compact block-32 Base-4 (`.elp4`) weight loading
//! - Runtime-dispatched x86_64 AVX2+FMA integer kernels (`Q8_0`, `Q4_K`, `Q6_K`, `Q5_0`, `Q4_0`, `I2_S`, `P4_3`)
//! - Portable scalar fallbacks on non-AVX2 hosts
//! - Multi-architecture support: Gemma-3, Qwen2 / Qwen2.5 (`CHUNK=256` batched prefill), and BitNet b1.58
//! - Scale-guarded `i64` Algorithm-Based Fault Tolerance (`ABFT`) self-healing for weight & scale bit-flips
//! - Runtime-selectable `INT8` (`Q8`) / `FP32` KV cache compression
//! - Sequential `HotSwapManager` and `MemoryBudgetGuard` RSS admission control

pub mod bitnet;
pub mod elp4;
pub mod f16;
pub mod gemma3;
pub mod gguf;
pub mod kv;
pub mod lifecycle;
pub mod pool;
pub mod qwen2;
pub mod simd;
pub mod trit5;
pub mod updater;
