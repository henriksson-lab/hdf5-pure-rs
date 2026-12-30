use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::sync::{Arc, Barrier, Condvar, Mutex, Once, PoisonError, TryLockError};
use std::thread::{self, JoinHandle, ThreadId};

use crate::error::ErrorStack;
use crate::hl::context::ApiContext;

#[derive(Debug, Default)]
pub struct ThreadPackage {
    initialized: AtomicBool,
}

impl ThreadPackage {
    pub fn init_package(&self) {
        self.initialized.store(true, Ordering::SeqCst);
    }

    pub fn term_package(&self) {
        self.initialized.store(false, Ordering::SeqCst);
    }

    pub fn pthread_first_thread_init(&self) {
        self.init_package();
    }

    pub fn c11_first_thread_init(&self) {
        self.init_package();
    }

    pub fn win32_process_enter(&self) {
        self.init_package();
    }

    pub fn top_term_package(&self) {
        self.term_package();
    }

    pub fn tinfo_term(&self) {
        self.term_package();
    }
}

#[derive(Debug, Default)]
pub struct TsMutex {
    state: Mutex<TsMutexState>,
}

#[derive(Debug, Default)]
struct TsMutexState {
    owner: Option<ThreadId>,
    /// Re-entry depth of the API lock, which libhdf5 creates recursive
    /// (H5TS__api_mutex_init uses a recursive mutex).
    api_depth: usize,
}

impl TsMutex {
    pub fn mutex_init() -> Self {
        Self::default()
    }

    pub fn mutex_trylock(&self) -> bool {
        let current = thread::current().id();
        // A poisoned inner lock only means another thread panicked while
        // holding it; the state is still consistent, so recover it rather
        // than reporting "busy" forever (which made mutex_lock spin).
        let mut state = match self.state.try_lock() {
            Ok(state) => state,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return false,
        };
        if state.owner.is_none() {
            state.owner = Some(current);
            return true;
        }
        false
    }

    pub fn mutex_lock(&self) {
        while !self.mutex_trylock() {
            thread::yield_now();
        }
    }

    pub fn mutex_unlock(&self) {
        let current = thread::current().id();
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let owner = state.owner;
        if owner == Some(current) {
            state.owner = None;
            return;
        }
        drop(state);
        match owner {
            Some(_) => panic!("mutex unlocked from a non-owning thread"),
            None => panic!("mutex unlocked while not locked"),
        }
    }

    pub fn mutex_destroy(self) {}

    pub fn mutex_acquire(&self) {
        self.mutex_lock();
    }

    pub fn mutex_release(&self) {
        self.mutex_unlock();
    }

    /// Acquire the API lock. Like libhdf5's recursive API mutex, the owning
    /// thread may re-enter; each acquire needs a matching `api_unlock`.
    pub fn api_lock(&self) {
        let current = thread::current().id();
        {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if state.owner == Some(current) {
                state.api_depth += 1;
                return;
            }
        }
        self.mutex_lock();
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .api_depth = 1;
    }

    pub fn api_mutex_release(&self) {
        self.api_unlock();
    }

    /// Release one level of the API lock; the mutex is freed when the
    /// outermost acquire is released.
    pub fn api_unlock(&self) {
        {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if state.owner != Some(thread::current().id()) {
                // Leave the owner's depth alone; mutex_unlock reports the
                // misuse without changing any state.
                drop(state);
                self.mutex_unlock();
                return;
            }
            if state.api_depth > 1 {
                state.api_depth -= 1;
                return;
            }
            state.api_depth = 0;
        }
        self.mutex_unlock();
    }
}

#[derive(Debug)]
pub struct TsSemaphore {
    count: Mutex<usize>,
    cv: Condvar,
}

impl TsSemaphore {
    pub fn semaphore_init(count: usize) -> Self {
        Self {
            count: Mutex::new(count),
            cv: Condvar::new(),
        }
    }

    pub fn semaphore_wait(&self) {
        let mut count = self.count.lock().unwrap_or_else(PoisonError::into_inner);
        while *count == 0 {
            count = self.cv.wait(count).unwrap_or_else(PoisonError::into_inner);
        }
        *count -= 1;
    }

    pub fn semaphore_signal(&self) {
        let mut count = self.count.lock().unwrap_or_else(PoisonError::into_inner);
        *count += 1;
        self.cv.notify_one();
    }

    pub fn semaphore_destroy(self) {}
}

pub struct TsThread {
    handle: Option<JoinHandle<()>>,
}

impl TsThread {
    /// Start a thread running `task`; fails when the OS refuses one.
    pub fn thread_create<F>(task: F) -> crate::error::Result<Self>
    where
        F: FnOnce() + Send + 'static,
    {
        let handle = thread::Builder::new()
            .spawn(task)
            .map_err(|err| crate::error::Error::Other(format!("unable to create thread: {err}")))?;
        Ok(Self {
            handle: Some(handle),
        })
    }

    pub fn thread_join(mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }

    pub fn thread_detach(mut self) {
        self.handle.take();
    }

    pub fn thread_yield() {
        thread::yield_now();
    }
}

#[derive(Debug)]
pub struct TsCondvar {
    cv: Condvar,
}

impl TsCondvar {
    pub fn cond_init() -> Self {
        Self { cv: Condvar::new() }
    }

    pub fn cond_signal(&self) {
        self.cv.notify_one();
    }

    pub fn cond_broadcast(&self) {
        self.cv.notify_all();
    }

    pub fn cond_destroy(self) {}
}

#[derive(Debug, Clone)]
pub struct TsBarrier {
    inner: Arc<Barrier>,
}

impl TsBarrier {
    pub fn barrier_init(participants: usize) -> Self {
        Self {
            inner: Arc::new(Barrier::new(participants)),
        }
    }

    pub fn barrier_wait(&self) -> bool {
        self.inner.wait().is_leader()
    }

    pub fn barrier_destroy(self) {}
}

#[derive(Debug, Default)]
pub struct TsRwLock {
    state: Mutex<RwLockState>,
    cv: Condvar,
    stats: RwLockStats,
}

#[derive(Debug, Default)]
struct RwLockState {
    readers: HashMap<ThreadId, usize>,
    writer: Option<ThreadId>,
    writer_recursion: usize,
}

#[derive(Debug, Default, Clone)]
pub struct RwLockStats {
    pub rdlocks: Arc<AtomicU64>,
    pub wrlocks: Arc<AtomicU64>,
    pub rdunlocks: Arc<AtomicU64>,
    pub wrunlocks: Arc<AtomicU64>,
}

impl TsRwLock {
    pub fn rwlock_init() -> Self {
        Self::default()
    }

    pub fn rwlock_rdlock(&self) {
        self.rdlock(false);
    }

    fn rdlock(&self, recursive: bool) {
        let current = thread::current().id();
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while state.writer.is_some() && !(recursive && state.writer == Some(current)) {
            state = self.cv.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        *state.readers.entry(current).or_insert(0) += 1;
        self.update_stats_rdlock();
    }

    pub fn rwlock_rdunlock(&self) {
        self.rdunlock();
    }

    fn rdunlock(&self) {
        let current = thread::current().id();
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let count = state
            .readers
            .get_mut(&current)
            .expect("rwlock read-unlocked by a thread without a read lock");
        *count -= 1;
        if *count == 0 {
            state.readers.remove(&current);
        }
        if state.readers.is_empty() {
            self.cv.notify_all();
        }
        self.update_stats_rd_unlock();
    }

    pub fn rwlock_wrlock(&self) {
        self.wrlock(false);
    }

    fn wrlock(&self, recursive: bool) {
        let current = thread::current().id();
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if recursive && state.writer == Some(current) {
            state.writer_recursion += 1;
            self.update_stats_wr_lock();
            return;
        }
        while state.writer.is_some() || !state.readers.is_empty() {
            state = self.cv.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        state.writer = Some(current);
        state.writer_recursion = 1;
        self.update_stats_wr_lock();
    }

    pub fn rwlock_trywrlock(&self) -> bool {
        self.trywrlock(false)
    }

    fn trywrlock(&self, recursive: bool) -> bool {
        let current = thread::current().id();
        if let Ok(mut state) = self.state.try_lock() {
            if recursive && state.writer == Some(current) {
                state.writer_recursion += 1;
                self.update_stats_wr_lock();
                return true;
            }
            if state.writer.is_none() && state.readers.is_empty() {
                state.writer = Some(current);
                state.writer_recursion = 1;
                return true;
            }
        }
        false
    }

    pub fn rwlock_wrunlock(&self) {
        self.wrunlock();
    }

    fn wrunlock(&self) {
        let current = thread::current().id();
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        match state.writer {
            Some(owner) if owner == current => {
                state.writer_recursion = state.writer_recursion.saturating_sub(1);
                if state.writer_recursion == 0 {
                    state.writer = None;
                    self.cv.notify_all();
                }
            }
            Some(_) => panic!("rwlock write-unlocked from a non-owning thread"),
            None => panic!("rwlock write-unlocked while not write-locked"),
        }
        self.update_stats_wr_unlock();
    }

    pub fn rwlock_destroy(self) {}

    pub fn rec_rwlock_init() -> Self {
        Self::rwlock_init()
    }

    pub fn rec_rwlock_destroy(self) {}

    /// Take a recursive read lock. A thread that holds the write lock is
    /// refused (returns false), as in `H5TS__rec_rwlock_rdlock`
    /// (H5TSrec_rwlock.c).
    pub fn rec_rwlock_rdlock(&self) -> bool {
        let current = thread::current().id();
        {
            let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if state.writer == Some(current) {
                return false;
            }
        }
        self.rdlock(true);
        true
    }

    pub fn rec_rwlock_wrlock(&self) {
        self.wrlock(true);
    }

    pub fn rec_rwlock_rdunlock(&self) {
        self.rdunlock();
    }

    pub fn rec_rwlock_wrunlock(&self) {
        self.wrunlock();
    }

    pub fn update_stats_rdlock(&self) {
        self.stats.rdlocks.fetch_add(1, Ordering::Relaxed);
    }

    pub fn update_stats_rd_lock_delay(&self) {
        self.update_stats_rdlock();
    }

    pub fn update_stats_rd_unlock(&self) {
        self.stats.rdunlocks.fetch_add(1, Ordering::Relaxed);
    }

    pub fn update_stats_wr_lock(&self) {
        self.stats.wrlocks.fetch_add(1, Ordering::Relaxed);
    }

    pub fn update_stats_wr_lock_delay(&self) {
        self.update_stats_wr_lock();
    }

    pub fn update_stats_wr_unlock(&self) {
        self.stats.wrunlocks.fetch_add(1, Ordering::Relaxed);
    }

    pub fn rec_rwlock_get_stats(&self) -> (u64, u64, u64, u64) {
        (
            self.stats.rdlocks.load(Ordering::Relaxed),
            self.stats.wrlocks.load(Ordering::Relaxed),
            self.stats.rdunlocks.load(Ordering::Relaxed),
            self.stats.wrunlocks.load(Ordering::Relaxed),
        )
    }

    pub fn rec_rwlock_reset_stats(&self) {
        self.stats.rdlocks.store(0, Ordering::Relaxed);
        self.stats.wrlocks.store(0, Ordering::Relaxed);
        self.stats.rdunlocks.store(0, Ordering::Relaxed);
        self.stats.wrunlocks.store(0, Ordering::Relaxed);
    }

    pub fn rec_rwlock_print_stats_fmt<W>(&self, out: &mut W) -> fmt::Result
    where
        W: fmt::Write + ?Sized,
    {
        let (rd, wr, rdu, wru) = self.rec_rwlock_get_stats();
        write!(
            out,
            "rdlock={rd}, wrlock={wr}, rdunlock={rdu}, wrunlock={wru}"
        )
    }

    pub fn rec_rwlock_print_stats_into(&self, out: &mut String) {
        out.clear();
        self.rec_rwlock_print_stats_fmt(out)
            .expect("writing to String cannot fail");
    }
}

type PoolTask = Box<dyn FnOnce() + Send + 'static>;

#[derive(Default)]
struct PoolState {
    queue: VecDeque<PoolTask>,
    /// Tasks queued or running.
    pending: usize,
    shutdown: bool,
}

#[derive(Default)]
struct PoolShared {
    state: Mutex<PoolState>,
    work: Condvar,
    idle: Condvar,
}

/// Task pool with a fixed number of worker threads, as `H5TS_pool_t`
/// (H5TSpool.c). Tasks queue up and the workers take them in order.
pub struct TsThreadPool {
    shared: Arc<PoolShared>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    num_threads: usize,
}

impl Default for TsThreadPool {
    /// A pool with one worker per available CPU.
    fn default() -> Self {
        let num_threads = thread::available_parallelism().map_or(1, usize::from);
        Self::with_threads(num_threads)
    }
}

impl TsThreadPool {
    /// Create a pool with `num_threads` workers. Like `H5TS_pool_create`,
    /// zero threads is refused.
    pub fn pool_create(num_threads: usize) -> Option<Self> {
        (num_threads > 0).then(|| Self::with_threads(num_threads))
    }

    fn with_threads(num_threads: usize) -> Self {
        Self {
            shared: Arc::new(PoolShared::default()),
            workers: Mutex::new(Vec::new()),
            num_threads,
        }
    }

    /// Number of worker threads the pool uses.
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Queue a task. Workers are started on demand, never more than the
    /// pool's thread count.
    pub fn pool_add_task<F>(&self, task: F)
    where
        F: FnOnce() + Send + 'static,
    {
        {
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            state.queue.push_back(Box::new(task));
            state.pending += 1;
        }
        self.shared.work.notify_one();
        let mut workers = self.workers.lock().unwrap_or_else(PoisonError::into_inner);
        if workers.len() < self.num_threads {
            let shared = Arc::clone(&self.shared);
            match thread::Builder::new().spawn(move || Self::worker(&shared)) {
                Ok(worker) => workers.push(worker),
                // With no worker at all, nothing would ever take the task:
                // run what is queued here instead.
                Err(_) if workers.is_empty() => {
                    drop(workers);
                    Self::run_queued(&self.shared);
                }
                // The running workers will get to it.
                Err(_) => {}
            }
        }
    }

    /// Run queued tasks on the calling thread until the queue is empty.
    fn run_queued(shared: &PoolShared) {
        loop {
            let Some(task) = shared
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .queue
                .pop_front()
            else {
                return;
            };
            Self::finish_task(shared, task);
        }
    }

    /// Run one task and count it done.
    fn finish_task(shared: &PoolShared, task: PoolTask) {
        // A panicking task must not leave `pending` counted forever.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task));
        let mut state = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.pending -= 1;
        if state.pending == 0 {
            shared.idle.notify_all();
        }
    }

    /// Worker loop (H5TS__pool_do): run queued tasks until shutdown.
    fn worker(shared: &PoolShared) {
        loop {
            let task = {
                let mut state = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
                loop {
                    if let Some(task) = state.queue.pop_front() {
                        break task;
                    }
                    if state.shutdown {
                        return;
                    }
                    state = shared
                        .work
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            };
            Self::finish_task(shared, task);
        }
    }

    /// Wait until every queued task has finished.
    pub fn pool_do(&self) {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while state.pending > 0 {
            state = self
                .shared
                .idle
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    pub fn pool_free(self) {
        drop(self);
    }

    /// Finish queued tasks, then stop and join the workers
    /// (H5TS_pool_destroy).
    pub fn pool_destroy(self) {
        drop(self);
    }
}

impl Drop for TsThreadPool {
    fn drop(&mut self) {
        self.shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .shutdown = true;
        self.shared.work.notify_all();
        let workers = std::mem::take(
            self.workers
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner),
        );
        for worker in workers {
            let _ = worker.join();
        }
    }
}

#[derive(Debug, Default)]
pub struct ThreadInfo {
    api_ctx: ApiContext,
    err_stack: ErrorStack,
    dlftt: usize,
}

impl ThreadInfo {
    pub fn tinfo_init() -> Self {
        Self::default()
    }

    pub fn tinfo_create() -> Self {
        Self::default()
    }

    pub fn thread_id() -> ThreadId {
        thread::current().id()
    }

    pub fn get_api_ctx_ptr(&mut self) -> &mut ApiContext {
        &mut self.api_ctx
    }

    pub fn get_err_stack(&mut self) -> &mut ErrorStack {
        &mut self.err_stack
    }

    pub fn get_dlftt(&self) -> usize {
        self.dlftt
    }

    pub fn set_dlftt(&mut self, value: usize) {
        self.dlftt = value;
    }

    pub fn inc_dlftt(&mut self) -> usize {
        self.dlftt += 1;
        self.dlftt
    }

    pub fn dec_dlftt(&mut self) -> usize {
        self.dlftt = self.dlftt.saturating_sub(1);
        self.dlftt
    }

    pub fn tinfo_destroy(self) {}
}

#[derive(Debug)]
pub struct TsKey<T> {
    value: Mutex<Option<T>>,
}

impl<T> TsKey<T> {
    pub fn key_create() -> Self {
        Self {
            value: Mutex::new(None),
        }
    }

    pub fn key_set_value(&self, value: T) {
        *self.value.lock().unwrap_or_else(PoisonError::into_inner) = Some(value);
    }

    pub fn key_with_value<R>(&self, f: impl FnOnce(&T) -> R) -> Option<R> {
        let value = self.value.lock().unwrap_or_else(PoisonError::into_inner);
        value.as_ref().map(f)
    }

    pub fn key_take_value(&self) -> Option<T> {
        self.value
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }

    pub fn key_delete(self) {}
}

impl<T: Clone> TsKey<T> {
    #[deprecated(
        since = "0.1.0",
        note = "use key_with_value for borrowed access or key_take_value for ownership transfer"
    )]
    pub fn key_get_value(&self) -> Option<T> {
        self.key_get_value_cloned()
    }

    pub fn key_get_value_cloned(&self) -> Option<T> {
        self.value
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

pub fn once(once: &Once, f: impl FnOnce()) {
    once.call_once(f);
}

pub fn atomic_init_int(value: i32) -> AtomicI32 {
    AtomicI32::new(value)
}

pub fn atomic_load_int(value: &AtomicI32) -> i32 {
    value.load(Ordering::SeqCst)
}

pub fn atomic_store_int(value: &AtomicI32, new_value: i32) {
    value.store(new_value, Ordering::SeqCst);
}

pub fn atomic_fetch_add_int(value: &AtomicI32, addend: i32) -> i32 {
    value.fetch_add(addend, Ordering::SeqCst)
}

pub fn atomic_fetch_sub_int(value: &AtomicI32, subtrahend: i32) -> i32 {
    value.fetch_sub(subtrahend, Ordering::SeqCst)
}

pub fn atomic_destroy_int(_value: AtomicI32) {}

pub fn atomic_init_uint(value: u32) -> AtomicU32 {
    AtomicU32::new(value)
}

pub fn atomic_load_uint(value: &AtomicU32) -> u32 {
    value.load(Ordering::SeqCst)
}

pub fn atomic_store_uint(value: &AtomicU32, new_value: u32) {
    value.store(new_value, Ordering::SeqCst);
}

pub fn atomic_fetch_add_uint(value: &AtomicU32, addend: u32) -> u32 {
    value.fetch_add(addend, Ordering::SeqCst)
}

pub fn atomic_fetch_sub_uint(value: &AtomicU32, subtrahend: u32) -> u32 {
    value.fetch_sub(subtrahend, Ordering::SeqCst)
}

pub fn atomic_destroy_uint(_value: AtomicU32) {}

pub fn atomic_init_voidp<T>(value: *mut T) -> AtomicPtr<T> {
    AtomicPtr::new(value)
}

pub fn atomic_exchange_voidp<T>(value: &AtomicPtr<T>, new_value: *mut T) -> *mut T {
    value.swap(new_value, Ordering::SeqCst)
}

pub fn atomic_destroy_voidp<T>(_value: AtomicPtr<T>) {}

pub fn atomic_init_usize(value: usize) -> AtomicUsize {
    AtomicUsize::new(value)
}

/// Worker count of the global internal thread pool (`H5TS_pool_g`); 0 when
/// no pool exists. Rust spawns scoped workers for each concurrent section
/// instead of keeping threads parked, so the pool is just its size.
static H5TS_POOL_THREADS: AtomicUsize = AtomicUsize::new(0);

/// `H5TS_currently_concurrent_g`: set while a concurrent section runs, so a
/// second section does not start inside or alongside it.
static H5TS_CURRENTLY_CONCURRENT: AtomicBool = AtomicBool::new(false);

/// `H5TSset_internal_threads` (upstream 1d946c7028, c0679f6bf5): set the
/// number of threads the library may use to accelerate parallelizable
/// operations, currently raw data reads of chunked datasets. A value of 0 or
/// 1 destroys the pool and disables internal multithreading; a single worker
/// has no benefit over the serial algorithm.
#[allow(non_snake_case)]
pub fn H5TSset_internal_threads(num_threads: u32) -> crate::error::Result<()> {
    let threads = if num_threads > 1 {
        usize::try_from(num_threads).map_err(|_| {
            crate::error::Error::InvalidFormat("internal thread count overflows usize".into())
        })?
    } else {
        0
    };
    H5TS_POOL_THREADS.store(threads, Ordering::SeqCst);
    Ok(())
}

/// Number of worker threads in the global pool, or 0 when it does not exist.
#[allow(non_snake_case)]
pub fn H5TS_pool_threads() -> usize {
    H5TS_POOL_THREADS.load(Ordering::SeqCst)
}

/// Whether a concurrent section is currently running.
#[allow(non_snake_case)]
pub fn H5TS_currently_concurrent() -> bool {
    H5TS_CURRENTLY_CONCURRENT.load(Ordering::SeqCst)
}

/// Guard for a concurrent section; clears `H5TS_currently_concurrent` on drop.
pub struct H5TSConcurrentSection {
    _private: (),
}

impl H5TSConcurrentSection {
    /// Enter a concurrent section, or return `None` when one is already
    /// running.
    pub fn enter() -> Option<Self> {
        H5TS_CURRENTLY_CONCURRENT
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .ok()
            .map(|_| Self { _private: () })
    }
}

impl Drop for H5TSConcurrentSection {
    fn drop(&mut self) {
        H5TS_CURRENTLY_CONCURRENT.store(false, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        atomic_fetch_add_int, atomic_init_int, atomic_load_int, TsKey, TsMutex, TsRwLock,
        TsThreadPool,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn api_lock_is_recursive_for_its_owner() {
        let mutex = TsMutex::mutex_init();
        mutex.api_lock();
        mutex.api_lock();
        mutex.api_unlock();
        // Still held after the inner release.
        assert!(!mutex.mutex_trylock());
        mutex.api_unlock();
        assert!(mutex.mutex_trylock());
        mutex.mutex_unlock();
    }

    #[test]
    fn poisoned_mutex_state_is_recovered() {
        let mutex = Arc::new(TsMutex::mutex_init());
        let poisoner = Arc::clone(&mutex);
        let _ = thread::spawn(move || {
            let _guard = poisoner.state.lock().unwrap();
            panic!("poison the inner lock");
        })
        .join();
        assert!(mutex.mutex_trylock());
        mutex.mutex_unlock();
    }

    #[test]
    fn threading_mutex_and_pool_do_real_work() {
        let mutex = TsMutex::mutex_init();
        assert!(mutex.mutex_trylock());
        mutex.mutex_unlock();

        let value = std::sync::Arc::new(atomic_init_int(0));
        let pool = TsThreadPool::default();
        for _ in 0..4 {
            let value = value.clone();
            pool.pool_add_task(move || {
                atomic_fetch_add_int(&value, 1);
            });
        }
        pool.pool_do();
        assert_eq!(atomic_load_int(&value), 4);
    }

    #[test]
    fn thread_pool_uses_a_fixed_number_of_workers() {
        assert!(TsThreadPool::pool_create(0).is_none());
        let pool = TsThreadPool::pool_create(2).unwrap();
        let running = std::sync::Arc::new(AtomicUsize::new(0));
        let peak = std::sync::Arc::new(AtomicUsize::new(0));
        for _ in 0..50 {
            let running = running.clone();
            let peak = peak.clone();
            pool.pool_add_task(move || {
                let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(1));
                running.fetch_sub(1, Ordering::SeqCst);
            });
        }
        pool.pool_do();
        assert!(peak.load(Ordering::SeqCst) <= 2);
        assert_eq!(pool.workers.lock().unwrap().len(), 2);
        pool.pool_destroy();
    }

    #[test]
    fn recursive_read_lock_is_refused_to_the_writer() {
        let lock = TsRwLock::rec_rwlock_init();
        lock.rec_rwlock_wrlock();
        assert!(!lock.rec_rwlock_rdlock());
        lock.rec_rwlock_wrunlock();
        assert!(lock.rec_rwlock_rdlock());
        lock.rec_rwlock_rdunlock();
    }

    #[test]
    fn threading_key_supports_borrowed_and_owned_access() {
        #[derive(Debug, PartialEq, Eq)]
        struct NoClone(String);

        let key = TsKey::key_create();
        key.key_set_value(NoClone("value".to_string()));

        assert_eq!(
            key.key_with_value(|value| value.0.as_str() == "value"),
            Some(true)
        );
        assert_eq!(key.key_take_value(), Some(NoClone("value".to_string())));
        assert!(key.key_with_value(|_| ()).is_none());
    }

    #[test]
    fn recursive_rwlock_stats_into_replaces_stale_output() {
        let lock = TsRwLock::rec_rwlock_init();
        assert!(lock.rec_rwlock_rdlock());
        lock.rec_rwlock_rdunlock();
        lock.rec_rwlock_wrlock();
        lock.rec_rwlock_wrunlock();

        let mut stats = String::from("stale");
        lock.rec_rwlock_print_stats_into(&mut stats);
        assert_eq!(stats, "rdlock=1, wrlock=1, rdunlock=1, wrunlock=1");

        lock.rec_rwlock_reset_stats();
        lock.rec_rwlock_print_stats_into(&mut stats);
        assert_eq!(stats, "rdlock=0, wrlock=0, rdunlock=0, wrunlock=0");
    }

    #[test]
    fn recursive_rwlock_allows_same_thread_write_reentry() {
        let lock = TsRwLock::rec_rwlock_init();
        lock.rec_rwlock_wrlock();
        lock.rec_rwlock_wrlock();
        assert!(!lock.rwlock_trywrlock());
        lock.rec_rwlock_wrunlock();
        assert!(!lock.rwlock_trywrlock());
        lock.rec_rwlock_wrunlock();
        assert!(lock.rwlock_trywrlock());
        lock.rwlock_wrunlock();
    }

    #[test]
    fn rwlock_holds_read_and_write_state_until_unlock() {
        let lock = TsRwLock::rwlock_init();

        lock.rwlock_rdlock();
        assert!(!lock.rwlock_trywrlock());
        lock.rwlock_rdunlock();

        assert!(lock.rwlock_trywrlock());
        assert!(!lock.rwlock_trywrlock());
        lock.rwlock_wrunlock();

        assert!(lock.rwlock_trywrlock());
        lock.rwlock_wrunlock();
    }

    #[test]
    #[should_panic(expected = "mutex unlocked while not locked")]
    fn mutex_unlock_without_lock_panics() {
        TsMutex::mutex_init().mutex_unlock();
    }

    #[test]
    #[should_panic(expected = "rwlock read-unlocked by a thread without a read lock")]
    fn rwlock_read_unlock_without_lock_panics() {
        TsRwLock::rwlock_init().rwlock_rdunlock();
    }

    #[test]
    #[should_panic(expected = "rwlock write-unlocked while not write-locked")]
    fn rwlock_write_unlock_without_lock_panics() {
        TsRwLock::rwlock_init().rwlock_wrunlock();
    }
}
