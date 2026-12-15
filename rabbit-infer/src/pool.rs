// SPDX-License-Identifier: GPL-2.0-only
//! A fixed set of threads that share the rows of one matrix product.
//!
//! A forward pass runs hundreds of products one after another, so the threads
//! are started once per session and wait between them: they spin for a short while, which
//! is what the next product usually needs, and then park. The calling thread
//! takes a share of the rows itself.
//!
//! Only the standard library is used. The one unsafe idea is that a worker
//! runs a closure that borrows from the stack of the caller: [`Pool::run`] does
//! not return, or unwind, before every worker is done with it.

use std::cell::UnsafeCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle, Thread};

use crate::error::{Error, Result};

/// Most threads a pool has, the caller included.
pub const MAX_THREADS: usize = 64;

/// Checks of a flag before a waiting thread parks.
const SPINS: u32 = 4096;

/// One piece of work for every thread of the pool.
#[derive(Clone)]
struct Job {
    /// Borrowed from the caller of [`Pool::run`] with its lifetime erased.
    task: *const (dyn Fn(usize) + Sync),
    /// Who to wake when the last worker is done.
    caller: Thread,
}

struct Shared {
    /// Counts the jobs; a worker runs one when it sees it change.
    epoch: AtomicU64,
    /// Workers that have not finished the current job.
    pending: AtomicUsize,
    stop: AtomicBool,
    /// Set by a worker whose task panicked.
    failed: AtomicBool,
    job: UnsafeCell<Option<Job>>,
}

// SAFETY: `job` is the only field that is not already shareable. The caller
// writes it while `pending` is zero, which means no worker reads it, and
// publishes it with the release of `epoch`. A worker reads it before it takes
// itself out of `pending`.
unsafe impl Sync for Shared {}
// SAFETY: the pointer in `job` names a closure that is `Sync`.
unsafe impl Send for Shared {}

/// Threads that wait for the rows of the next product.
pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Pool {
    /// A pool of `threads` threads, the caller being one of them.
    pub fn new(threads: usize) -> Result<Self> {
        if !(1..=MAX_THREADS).contains(&threads) {
            return Err(Error::new(format!(
                "pool: {threads} threads is outside 1 to {MAX_THREADS}"
            )));
        }
        let mut pool = Self {
            shared: Arc::new(Shared {
                epoch: AtomicU64::new(0),
                pending: AtomicUsize::new(0),
                stop: AtomicBool::new(false),
                failed: AtomicBool::new(false),
                job: UnsafeCell::new(None),
            }),
            workers: Vec::with_capacity(threads - 1),
        };
        for index in 1..threads {
            let shared = Arc::clone(&pool.shared);
            let worker = thread::Builder::new()
                .spawn(move || work(&shared, index))
                .map_err(|error| Error::new(format!("pool: cannot start a thread: {error}")))?;
            pool.workers.push(worker);
        }
        Ok(pool)
    }

    /// Threads of the pool, the caller included.
    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Call `task` once with every index below [`Self::threads`], each on its
    /// own thread, and return when all of them have.
    fn run(&mut self, task: &(dyn Fn(usize) + Sync)) {
        if self.workers.is_empty() {
            return task(0);
        }
        // SAFETY: only the lifetime changes. `Wait` below keeps this frame,
        // and with it everything `task` borrows, until no worker can call it.
        let task_for_workers: &'static (dyn Fn(usize) + Sync) =
            unsafe { std::mem::transmute(task) };
        // SAFETY: `pending` is zero, because every earlier `run` waited for it,
        // and `&mut self` keeps other callers out.
        unsafe {
            *self.shared.job.get() = Some(Job {
                task: task_for_workers,
                caller: thread::current(),
            });
        }
        self.shared
            .pending
            .store(self.workers.len(), Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        for worker in &self.workers {
            worker.thread().unpark();
        }
        let wait = Wait(&self.shared);
        task(0);
        drop(wait);
        // Taken, so the next job starts clean.
        assert!(
            !self.shared.failed.swap(false, Ordering::Relaxed),
            "pool: a worker panicked"
        );
    }

    /// Split `out` into one run of rows per thread and call `product` with the
    /// index of the first row of each run and its slots.
    ///
    /// Every run starts at a multiple of `grain`. A kernel that takes its rows
    /// `grain` at a time and the rest one by one, in another order of the
    /// additions, then treats every row as it does when one call has them all,
    /// so the bits do not depend on the number of threads.
    pub fn split_rows(
        &mut self,
        out: &mut [f32],
        grain: usize,
        product: impl Fn(usize, &mut [f32]) -> Result<()> + Sync,
    ) -> Result<()> {
        self.split_rows_strided(out, 1, grain, product)
    }

    /// [`Self::split_rows`] for an output that holds `stride` values per row,
    /// such as the products of several tokens: `product` gets the first row and
    /// the `stride` values of each row of its run.
    pub fn split_rows_strided(
        &mut self,
        out: &mut [f32],
        stride: usize,
        grain: usize,
        product: impl Fn(usize, &mut [f32]) -> Result<()> + Sync,
    ) -> Result<()> {
        let stride = stride.max(1);
        if !out.len().is_multiple_of(stride) {
            return Err(Error::new("pool: the output is not a whole number of rows"));
        }
        let rows = out.len() / stride;
        let grain = grain.max(1);
        let groups = rows.div_ceil(grain);
        let parts = self.threads().min(groups);
        if parts <= 1 {
            return product(0, out);
        }
        let slots = Slots(out.as_mut_ptr());
        let failure = Mutex::new(None);
        self.run(&|index| {
            if index >= parts {
                return;
            }
            let first = (groups * index / parts * grain).min(rows);
            let end = (groups * (index + 1) / parts * grain).min(rows);
            // SAFETY: the ranges of the indices do not overlap and lie inside
            // `out`, which is borrowed until `run` returns.
            let chunk = unsafe {
                std::slice::from_raw_parts_mut(
                    slots.get().add(first * stride),
                    (end - first) * stride,
                )
            };
            if let Err(error) = product(first, chunk) {
                if let Ok(mut slot) = failure.lock() {
                    slot.get_or_insert(error);
                }
            }
        });
        match failure.into_inner() {
            Ok(Some(error)) => Err(error),
            Ok(None) => Ok(()),
            Err(_) => Err(Error::new("pool: a product panicked")),
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        for worker in self.workers.drain(..) {
            worker.thread().unpark();
            // A worker that panicked has already been reported by `run`.
            let _ = worker.join();
        }
    }
}

/// The first slot of the output, which every thread offsets on its own.
struct Slots(*mut f32);

impl Slots {
    fn get(&self) -> *mut f32 {
        self.0
    }
}

// SAFETY: the threads write disjoint ranges of the slots.
unsafe impl Sync for Slots {}

/// Waits, when dropped, until no worker is running the current job.
struct Wait<'a>(&'a Shared);

impl Drop for Wait<'_> {
    fn drop(&mut self) {
        wait_until(|| self.0.pending.load(Ordering::Acquire) == 0);
    }
}

/// Spin for a while and then park until `done` holds. Whoever makes it hold
/// unparks the thread afterwards.
fn wait_until(done: impl Fn() -> bool) {
    let mut spins = 0;
    while !done() {
        if spins < SPINS {
            spins += 1;
            std::hint::spin_loop();
        } else {
            thread::park();
        }
    }
}

fn work(shared: &Shared, index: usize) {
    let mut seen = 0;
    loop {
        wait_until(|| shared.epoch.load(Ordering::Acquire) != seen);
        seen = shared.epoch.load(Ordering::Acquire);
        if shared.stop.load(Ordering::Relaxed) {
            return;
        }
        // SAFETY: the job of this epoch is in place, and the caller does not
        // write it again before this worker is counted out below.
        let Some(job) = (unsafe { (*shared.job.get()).clone() }) else {
            return;
        };
        // SAFETY: the caller waits for this worker to leave `pending`, so the
        // closure and what it borrows are alive. A panic is caught so the
        // thread stays for the next job; `run` passes it on to the caller.
        let task = unsafe { &*job.task };
        if catch_unwind(AssertUnwindSafe(|| task(index))).is_err() {
            shared.failed.store(true, Ordering::Relaxed);
        }
        if shared.pending.fetch_sub(1, Ordering::Release) == 1 {
            job.caller.unpark();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{matvec, quant};

    #[test]
    fn every_row_is_written_once_whatever_the_thread_count() {
        for threads in [1, 2, 3, 8] {
            let mut pool = Pool::new(threads).unwrap();
            for rows in [0, 1, 2, 7, 64] {
                let mut out = vec![0.0f32; rows];
                for _ in 0..50 {
                    pool.split_rows(&mut out, 4, |first, chunk| {
                        assert_eq!(first % 4, 0);
                        for (offset, slot) in chunk.iter_mut().enumerate() {
                            *slot += (first + offset) as f32;
                        }
                        Ok(())
                    })
                    .unwrap();
                }
                let expected: Vec<f32> = (0..rows).map(|row| 50.0 * row as f32).collect();
                assert_eq!(out, expected, "threads={threads} rows={rows}");
            }
        }
    }

    #[test]
    fn the_error_of_a_part_is_returned_and_the_pool_keeps_working() {
        let mut pool = Pool::new(4).unwrap();
        let mut out = [0.0f32; 16];
        let failed = pool.split_rows(&mut out, 1, |first, _| match first {
            0 => Ok(()),
            _ => Err(Error::new("no")),
        });
        assert!(failed.is_err());
        assert!(pool.split_rows(&mut out, 1, |_, _| Ok(())).is_ok());
    }

    #[test]
    fn a_panic_of_a_worker_reaches_the_caller() {
        let mut pool = Pool::new(2).unwrap();
        let mut out = [0.0f32; 2];
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.split_rows(&mut out, 1, |first, _| {
                assert_eq!(first, 0, "the second part fails");
                Ok(())
            })
        }));
        assert!(caught.is_err());
        assert!(pool.split_rows(&mut out, 1, |_, _| Ok(())).is_ok());
    }

    #[test]
    fn every_kernel_writes_the_same_bits_from_split_rows() {
        // Rows that leave a remainder after the row tiles.
        const ROWS: usize = 37;
        const COLUMNS: usize = 64;
        type Kernel = fn(&[u8], usize, usize, &[f32], &mut [f32]) -> Result<()>;
        let floats: Vec<f32> = (0..ROWS * COLUMNS)
            .map(|index| ((index * 7919) % 1009) as f32 / 1009.0 - 0.5)
            .collect();
        let bytes = |width: usize, of: fn(f32) -> u32| -> Vec<u8> {
            floats
                .iter()
                .flat_map(|&value| of(value).to_le_bytes()[..width].to_vec())
                .collect()
        };
        let q4: Vec<u8> = floats
            .chunks(COLUMNS)
            .flat_map(|row| {
                let mut out = vec![0u8; quant::row_bytes(COLUMNS).unwrap()];
                for (values, block) in row
                    .chunks(quant::BLOCK)
                    .zip(out.chunks_mut(quant::BLOCK_BYTES))
                {
                    quant::quantize_block(values, block).unwrap();
                }
                out
            })
            .collect();
        let cases: [(&str, Vec<u8>, Kernel); 5] = [
            ("bf16", bytes(2, |v| v.to_bits() >> 16), matvec::matvec_bf16),
            (
                "f16",
                bytes(2, |v| quant::f32_to_half(v).into()),
                matvec::matvec_f16,
            ),
            ("f32", bytes(4, f32::to_bits), matvec::matvec_f32),
            ("q4", q4, matvec::matvec_q4),
            (
                "q8",
                crate::synthetic::quantize_q8_rows(&floats, COLUMNS),
                matvec::matvec_q8,
            ),
        ];
        let input = &floats[..COLUMNS];
        let mut pool = Pool::new(3).unwrap();
        for (name, weights, kernel) in cases {
            let row_bytes = weights.len() / ROWS;
            let mut whole = [0.0f32; ROWS];
            kernel(&weights, ROWS, COLUMNS, input, &mut whole).unwrap();
            let mut split = [0.0f32; ROWS];
            pool.split_rows(&mut split, matvec::ROW_TILE, |first, chunk| {
                let weights = &weights[first * row_bytes..][..chunk.len() * row_bytes];
                kernel(weights, chunk.len(), COLUMNS, input, chunk)
            })
            .unwrap();
            assert_eq!(split.map(f32::to_bits), whole.map(f32::to_bits), "{name}");
        }
    }

    #[test]
    fn a_thread_count_outside_the_range_is_refused() {
        assert!(Pool::new(0).is_err());
        assert!(Pool::new(MAX_THREADS + 1).is_err());
    }
}
