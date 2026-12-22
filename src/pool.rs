//! Zero-dependency persistent Worker ThreadPool (`electron`).
//!
//! Spawns `n_threads - 1` OS worker threads ONCE at model/engine startup and
//! reuses them across all 127+ matvecs per token via an atomic epoch counter
//! with brief spin-wait before parking on `Condvar` — eliminating `508`
//! `CreateThread` syscalls per generated token from prior iterations.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

struct JobDescriptor {
    epoch: u64,
    active_shards: usize,
    total_items: usize,
    thunk: unsafe fn(*const (), usize, usize),
    ctx: *const (),
    shutdown: bool,
}

// Safety: `thunk` and `ctx` are only accessed during an active epoch while the calling thread
// blocks until `remaining == 0`, guaranteeing all `Sync` invariants on `ctx`.
unsafe impl Send for JobDescriptor {}

struct Shared {
    epoch_fast: AtomicU64,
    remaining: AtomicUsize,
    mu: Mutex<JobDescriptor>,
    cv: Condvar,
}

pub struct ThreadPool {
    n_threads: usize,
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl ThreadPool {
    pub fn new(n_threads: usize) -> Self {
        let n = n_threads.max(1);
        let shared = Arc::new(Shared {
            epoch_fast: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            mu: Mutex::new(JobDescriptor {
                epoch: 0,
                active_shards: 0,
                total_items: 0,
                thunk: noop_thunk,
                ctx: std::ptr::null(),
                shutdown: false,
            }),
            cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(n.saturating_sub(1));
        for worker_id in 1..n {
            let s = Arc::clone(&shared);
            workers.push(thread::spawn(move || worker_loop(worker_id, s)));
        }

        Self {
            n_threads: n,
            shared,
            workers,
        }
    }

    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    /// Execute `f(start, end)` sharded cleanly over `[0, total_items)` across `n_threads`.
    pub fn parallel_for<F>(&self, total_items: usize, f: &F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total_items == 0 {
            return;
        }
        let active = self.n_threads.min(total_items);
        if active <= 1 {
            f(0, total_items);
            return;
        }

        unsafe fn call_thunk<F: Fn(usize, usize) + Sync>(ctx: *const (), start: usize, end: usize) {
            let func = &*(ctx as *const F);
            func(start, end);
        }

        let ctx_ptr = (f as *const F) as *const ();
        let new_epoch;
        {
            let mut job = self.shared.mu.lock().unwrap();
            job.epoch += 1;
            new_epoch = job.epoch;
            job.active_shards = active;
            job.total_items = total_items;
            job.thunk = call_thunk::<F>;
            job.ctx = ctx_ptr;
            self.shared.remaining.store(active - 1, Ordering::Release);
            self.shared.epoch_fast.store(new_epoch, Ordering::Release);
            self.shared.cv.notify_all();
        }

        // Calling thread always executes shard 0 deterministically.
        let chunk = total_items.div_ceil(active);
        let s0_end = chunk.min(total_items);
        if s0_end > 0 {
            f(0, s0_end);
        }

        // Brief spin absorbs back-to-back matvecs; yielding after 4096 spins prevents CPU starvation under oversubscription.
        let mut spins = 0u32;
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            if spins < 4096 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        {
            let mut job = self.shared.mu.lock().unwrap();
            job.shutdown = true;
            job.epoch += 1;
            self.shared.epoch_fast.store(job.epoch, Ordering::Release);
            self.shared.cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

unsafe fn noop_thunk(_ctx: *const (), _start: usize, _end: usize) {}

fn worker_loop(shard_id: usize, shared: Arc<Shared>) {
    let mut seen_epoch = 0u64;
    loop {
        // Brief spin to absorb back-to-back matvec calls without OS condvar park latency.
        let mut spins = 0u32;
        while shared.epoch_fast.load(Ordering::Acquire) == seen_epoch && spins < 2000 {
            std::hint::spin_loop();
            spins += 1;
        }

        let (epoch, active_shards, total_items, thunk, ctx) = {
            let mut job = shared.mu.lock().unwrap();
            while !job.shutdown && job.epoch == seen_epoch {
                job = shared.cv.wait(job).unwrap();
            }
            if job.shutdown {
                return;
            }
            (job.epoch, job.active_shards, job.total_items, job.thunk, job.ctx)
        };

        seen_epoch = epoch;
        if shard_id < active_shards {
            let chunk = total_items.div_ceil(active_shards);
            let start = shard_id * chunk;
            let end = (start + chunk).min(total_items);
            if start < end {
                unsafe { thunk(ctx, start, end) };
            }
            shared.remaining.fetch_sub(1, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn pool_oversubscribed_parallel_stress() {
        let mut handles = Vec::new();
        for _ in 0..4 {
            handles.push(thread::spawn(|| {
                let pool = ThreadPool::new(4);
                for epoch in 0..50usize {
                    let sum = AtomicU64::new(0);
                    pool.parallel_for(256, &|s, e| {
                        let mut local = 0u64;
                        for i in s..e {
                            local += (i + epoch) as u64;
                        }
                        sum.fetch_add(local, Ordering::Relaxed);
                    });
                    let expected: u64 = (0..256).map(|i| (i + epoch) as u64).sum();
                    assert_eq!(sum.load(Ordering::Acquire), expected);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }
}
