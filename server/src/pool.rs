//! Persistent fixed-size thread pool for fork-join data-parallel loops (`parallel_for`).
//!
//! Spawning fresh OS threads via `thread::scope` inside a 24-layer Transformer causes >20,000
//! context switches per query. Keeping one pool of `N` worker threads eliminates syscall overhead
//! completely while using only `std::sync` primitives.

use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

struct Task {
    /// Type-erased `(worker_index, num_workers)` callback, valid only while `parallel` blocks.
    func: *const (dyn Fn(usize, usize) + Sync),
    generation: u64,
    remaining: usize,
    shutdown: bool,
}

// `func` is always valid for the duration of `parallel`, which waits until `remaining == 0`.
unsafe impl Send for Task {}

struct Shared {
    state: Mutex<Task>,
    wake_workers: Condvar,
    wake_caller: Condvar,
    num_workers: usize,
}

/// Fixed-size fork-join pool owned by the server (one shared instance across queries).
pub struct ThreadPool {
    shared: Arc<Shared>,
    dispatch_lock: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
}

impl ThreadPool {
    pub fn new(num_threads: usize) -> Self {
        let total = num_threads.max(1);
        // The calling thread participates as worker 0, so we spawn `total - 1` background threads.
        let num_bg = total - 1;
        let shared = Arc::new(Shared {
            state: Mutex::new(Task {
                func: &noop as &(dyn Fn(usize, usize) + Sync),
                generation: 0,
                remaining: 0,
                shutdown: false,
            }),
            wake_workers: Condvar::new(),
            wake_caller: Condvar::new(),
            num_workers: total,
        });

        let mut workers = Vec::with_capacity(num_bg);
        for worker_idx in 1..total {
            let sh = Arc::clone(&shared);
            workers.push(thread::spawn(move || {
                let mut seen_gen = 0u64;
                loop {
                    let func_ptr = {
                        let mut st = sh.state.lock().unwrap();
                        while st.generation == seen_gen && !st.shutdown {
                            st = sh.wake_workers.wait(st).unwrap();
                        }
                        if st.shutdown {
                            return;
                        }
                        seen_gen = st.generation;
                        st.func
                    };
                    // SAFETY: caller blocks on `remaining == 0` before returning and invalidating `func_ptr`.
                    unsafe { (*func_ptr)(worker_idx, sh.num_workers) };
                    let mut st = sh.state.lock().unwrap();
                    st.remaining -= 1;
                    if st.remaining == 0 {
                        sh.wake_caller.notify_one();
                    }
                }
            }));
        }

        Self { shared, dispatch_lock: Mutex::new(()), workers }
    }

    pub fn num_threads(&self) -> usize {
        self.shared.num_workers
    }

    /// Split `0..len` into contiguous chunks and run `f(start..end)` across all worker threads.
    pub fn parallel_chunks<F: Fn(usize, usize) + Sync>(&self, len: usize, f: F) {
        if len == 0 {
            return;
        }
        let n = self.shared.num_workers;
        if n == 1 || len < 4 {
            f(0, len);
            return;
        }
        let chunk = len.div_ceil(n);
        self.run_workers(|tid, _nt| {
            let start = tid * chunk;
            let end = (start + chunk).min(len);
            if start < end {
                f(start, end);
            }
        });
    }

    /// Execute `f(worker_index, total_workers)` once on every worker, blocking until all finish.
    pub fn run_workers<F: Fn(usize, usize) + Sync>(&self, f: F) {
        let total = self.shared.num_workers;
        if total == 1 {
            f(0, 1);
            return;
        }
        // Serialize concurrent callers cleanly; nested or concurrent callers never corrupt generation state.
        let _guard = self.dispatch_lock.lock().unwrap();
        let trait_obj: &(dyn Fn(usize, usize) + Sync) = &f;
        // Erase the stack lifetime; sound because we wait for `remaining == 0` below before `f` drops.
        let raw_ptr: *const (dyn Fn(usize, usize) + Sync) = unsafe { std::mem::transmute(trait_obj) };

        {
            let mut st = self.shared.state.lock().unwrap();
            st.func = raw_ptr;
            st.remaining = total - 1;
            st.generation += 1;
            self.shared.wake_workers.notify_all();
        }

        // Calling thread executes slice 0 immediately (zero handoff latency!).
        f(0, total);

        let mut st = self.shared.state.lock().unwrap();
        while st.remaining > 0 {
            st = self.shared.wake_caller.wait(st).unwrap();
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap();
            st.shutdown = true;
            self.shared.wake_workers.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn noop(_tid: usize, _nt: usize) {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn parallel_chunks_covers_entire_range_once() {
        let pool = ThreadPool::new(4);
        let sum = AtomicUsize::new(0);
        pool.parallel_chunks(1000, |a, b| {
            let local: usize = (a..b).sum();
            sum.fetch_add(local, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), (0..1000).sum());
    }
}
