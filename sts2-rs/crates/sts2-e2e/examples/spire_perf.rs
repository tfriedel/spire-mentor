#![allow(unsafe_code)]
#[global_allocator]
static GLOBAL: sts2_core::alloc::MiMalloc = sts2_core::alloc::MiMalloc;
// Fixed game-worker pool. The parent chooses each action with the published GPU policy.
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    mpsc, Arc,
};
use sts2_e2e::env::{parse_character_for, CharacterId, E2eEnv, Step};
use sts2_e2e::net::{E2eNet, PolicyRow};
use sts2_e2e::tokens::encode_sparse_for;
use sts2_e2e::tokens::TokCache;

#[derive(Clone)]
struct Lane {
    big_bag: Option<Box<BagState<96>>>,
    tiny_bag: Option<Box<BagState<48>>>,
    ooc_bag: Option<Box<BagState<96>>>,
    stop_at: usize,
    prime_floor: Option<(u8, i32)>,
    seed: i64,
    env: E2eEnv,
    cache: TokCache,
    decisions: usize,
    offered: usize,
    hash: u64,
}
impl Lane {
    fn new(
        seed: i64,
        character: CharacterId,
        native_piles: bool,
        lazy: bool,
        lazy_preview: bool,
    ) -> Self {
        Self {
            big_bag: None,
            tiny_bag: None,
            ooc_bag: None,
            stop_at: usize::MAX,
            prime_floor: None,
            seed,
            env: E2eEnv::new_for(seed, character)
                .with_compact_policy()
                .with_native_piles(native_piles)
                .with_deferred_observation(native_piles && lazy)
                .with_lazy_previews(native_piles && lazy_preview),
            cache: TokCache::new(),
            decisions: 0,
            offered: 0,
            hash: 0xcbf29ce484222325,
        }
    }
    fn step(&mut self, action: Option<usize>) -> Step {
        if let Some(a) = action {
            assert!(a < self.offered);
            self.hash = (self.hash ^ (a as u64)).wrapping_mul(0x100000001b3);
            self.decisions += 1;
            self.env.step(a)
        } else {
            self.env.reset()
        }
    }
}

include!("spire_perf/sparse_row.rs");
include!("spire_perf/bag_cache.rs");
include!("spire_perf/aux_features.rs");
include!("spire_perf/compact_entry8.rs");
include!("spire_perf/cached_experts.rs");
mod tiny_model {
    include!("spire_perf/cached_tiny.rs");
}
use std::collections::VecDeque;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::sync::{Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[derive(Clone)]
struct Job {
    games: Vec<Lane>,
    choices: Vec<usize>,
    bytes: Vec<u8>,
    next_initial: Option<(usize, usize)>,
}
struct Pool {
    state: Mutex<(VecDeque<Job>, bool)>,
    wake: Condvar,
}
impl Pool {
    fn take(&self) -> Option<Job> {
        let mut inner = self.state.lock().ok()?;
        loop {
            if inner.1 {
                return None;
            }
            if let Some(job) = inner.0.pop_front() {
                return Some(job);
            }
            inner = self.wake.wait(inner).ok()?;
        }
    }
    fn post(&self, jobs: impl IntoIterator<Item = Job>) {
        let mut inner = self.state.lock().unwrap();
        inner.0.extend(jobs);
        drop(inner);
        self.wake.notify_all();
    }
    fn stop(&self) {
        let mut s = self.state.lock().unwrap();
        s.1 = true;
        s.0.clear();
        drop(s);
        self.wake.notify_all();
    }
}
enum Finished {
    Job(Job),
    End(String),
    Failure(String),
}
struct Engine {
    pool: Arc<Pool>,
    workers: Vec<JoinHandle<()>>,
    rx: mpsc::Receiver<Finished>,
    output: Vec<u8>,
    batch: Vec<Job>,
    pending: VecDeque<Job>,
    chunk_count: usize,
    live: usize,
    results: Vec<String>,
    error: CString,
    ordered: bool,
    snapshot: Vec<Job>,
    can_restore: bool,
    local: Arc<AtomicU64>,
    routing: Arc<AtomicBool>,
    margin: Arc<std::sync::atomic::AtomicU32>,
    tiny_margin: Arc<std::sync::atomic::AtomicU32>,
    ooc_cut: Arc<std::sync::atomic::AtomicU32>,
    ooc_count: Arc<AtomicU64>,
    nonblocking: bool,
}
impl Engine {
    fn create(
        path: &str,
        start: i64,
        count: usize,
        lanes: usize,
        workers: usize,
        chunk: usize,
        opening: Option<&str>,
        quick: Option<(&str, f32)>,
        tiny: Option<(&str, f32)>,
        ooc: Option<(&str, f32)>,
        nonblocking: bool,
    ) -> Result<Self, String> {
        if count == 0 || lanes == 0 || workers == 0 || chunk == 0 {
            return Err("positive dimensions required".into());
        }
        let net = Arc::new(
            E2eNet::from_bytes(&std::fs::read(path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?,
        );
        let lanes = lanes.min(count);
        let mut queue = VecDeque::new();
        for begin in (0..lanes).step_by(chunk) {
            queue.push_back(Job {
                games: Vec::new(),
                choices: Vec::new(),
                bytes: Vec::new(),
                next_initial: Some((begin, (begin + chunk).min(lanes))),
            });
        }
        let mut prefixes = Vec::new();
        if let Some(path) = opening {
            let b = std::fs::read(path).map_err(|e| e.to_string())?;
            let mut off = 0;
            for _ in 0..lanes {
                if off + 2 > b.len() {
                    return Err("short opening table".into());
                }
                let len = u16::from_le_bytes(b[off..off + 2].try_into().unwrap()) as usize;
                off += 2;
                if off + len > b.len() {
                    return Err("truncated opening".into());
                }
                prefixes.push(b[off..off + len].to_vec());
                off += len;
            }
            if off != b.len() {
                return Err("excess opening data".into());
            }
        }
        let local = Arc::new(AtomicU64::new(0));
        let routing = Arc::new(AtomicBool::new(opening.is_none()));
        let quick = match quick {
            Some((p, t)) => Some(Arc::new(QuickNet::load(p, t)?)),
            None => None,
        };
        let margin = Arc::new(std::sync::atomic::AtomicU32::new(
            quick
                .as_ref()
                .map_or(f32::INFINITY, |q| q.threshold)
                .to_bits(),
        ));
        let tiny_margin = Arc::new(std::sync::atomic::AtomicU32::new(
            tiny.map_or(f32::INFINITY, |v| v.1).to_bits(),
        ));
        let tiny = tiny
            .map(|(path, _)| tiny_model::Tiny::load(path))
            .transpose()?
            .map(Arc::new);
        let ooc_cut = Arc::new(std::sync::atomic::AtomicU32::new(
            ooc.map_or(f32::INFINITY, |x| x.1).to_bits(),
        ));
        let ooc_count = Arc::new(AtomicU64::new(0));
        let ooc = ooc
            .map(|(p, t)| QuickNet::load(p, t))
            .transpose()?
            .map(Arc::new);
        let prefixes = Arc::new(prefixes);
        let chunk_count = queue.len();
        let pool = Arc::new(Pool {
            state: Mutex::new((queue, false)),
            wake: Condvar::new(),
        });
        let next = Arc::new(AtomicUsize::new(lanes));
        let (tx, rx) = mpsc::channel();
        let mut handles = Vec::new();
        for _ in 0..workers.min(chunk_count) {
            let ooc = ooc.clone();
            let ooc_cut = ooc_cut.clone();
            let ooc_count = ooc_count.clone();
            let tiny = tiny.clone();
            let tiny_margin = tiny_margin.clone();
            let margin = margin.clone();
            let local = local.clone();
            let quick = quick.clone();
            let route = routing.clone();
            let jobs = pool.clone();
            let tx = tx.clone();
            let prefixes = prefixes.clone();
            let net = net.clone();
            let next = next.clone();
            let handle = std::thread::spawn(move || {
                let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                    || -> Result<(), String> {
                        let build = net.build().map_err(|e| e.to_string())?;
                        let _scope = sts2_e2e::build::Scope::enter(build);
                        let character =
                            parse_character_for("Ironclad", build).map_err(|e| e.to_string())?;
                        let plain = !net.fills("chars");
                        let lazy = quick.is_some() || tiny.is_some();
                        let lazy_preview = tiny.is_some();
                        let mut numeric = Vec::new();
                        let mut scratch = Vec::new();
                        let mut tiny_scratch = Vec::new();
                        let mut big_opt = OptTable::new();
                        let mut tiny_opt = OptTable::new();
                        let mut ooc_opt = OptTable::new();
                        while let Some(mut job) = jobs.take() {
                            let initial = job.next_initial.is_some();
                            if let Some((first, last)) = job.next_initial.take() {
                                job.games = (first..last)
                                    .map(|i| {
                                        Lane::new(
                                            start + i as i64,
                                            character,
                                            plain,
                                            lazy,
                                            lazy_preview,
                                        )
                                    })
                                    .collect();
                            }
                            job.bytes.clear();
                            let mut index = 0;
                            job.games.retain_mut(|g|{
                            let action=job.choices.get(index).copied();index+=1;
                            let mut step=g.step(action);
                            if initial && !prefixes.is_empty(){
                                let ix=(g.seed-start) as usize; let mut previous=None;
                                for &a in &prefixes[ix] {
                                    if let Step::Decision(d)=&step {
                                        if previous!=Some((d.act,d.floor)){
                                            sts2_e2e::tokens::prime(d,g.env.rm(),&mut g.cache);previous=Some((d.act,d.floor));
                                        }
                                        g.offered=d.members.len();step=g.step(Some(a as usize));
                                    } else {break;}
                                }
                            }
                            loop {match step {
                                Step::Decision(mut d)=>{
                                    if g.decisions>=g.stop_at{return false}
                                    let pos=(d.act,d.floor);
                                    let cut=f32::from_bits(margin.load(Ordering::Relaxed));
                                    let tcut=f32::from_bits(tiny_margin.load(Ordering::Relaxed));
                                    if route.load(Ordering::Relaxed){
                                      let mut selected=None;
                                      if let Some(lite)=tiny.as_ref().filter(|_|tcut.is_finite()){
                                        if let Some(input)=native_features(&d,g.env.rm(),false){selected=lite.choose(&input,&mut tiny_scratch,tcut,g.tiny_bag.get_or_insert_with(Default::default),&mut tiny_opt);}
                                      }
                                      if selected.is_none() {
                                        if let Some(policy)=quick.as_ref().filter(|_|cut.is_finite()) {
                                            g.env.prepare_previews(&mut d);
                                            if let Some(input)=compact_turn(&d,g.env.rm()){selected=policy.choose(&input,&mut scratch,cut,g.big_bag.get_or_insert_with(Default::default),&mut big_opt);}
                                        }
                                      }
                                      if let Some(a)=selected{
                                        if g.prime_floor!=Some(pos){sts2_e2e::tokens::prime(&d,g.env.rm(),&mut g.cache);g.prime_floor=Some(pos);}
                                        g.offered=d.members.len();step=g.step(Some(a));local.fetch_add(1,Ordering::Relaxed);continue;
                                      }
                                    }
                                    g.prime_floor=Some(pos);
                                    g.env.hydrate(&mut d).unwrap();
                                    let r=encode_sparse_for(&net,&d,g.env.rm(),&mut g.cache,&mut numeric).unwrap();
                                    g.offered=r.cls_kind.len();if g.decisions>=g.stop_at{return false}
                                    let ocut=f32::from_bits(ooc_cut.load(Ordering::Relaxed));
                                    if (!r.is_combat || d.dtype!=sts2_e2e::contracts::dt::COMBAT_TURN) && route.load(Ordering::Relaxed) && ocut.is_finite() {
                                        if let Some(policy)=ooc.as_ref() {
                                            let cat=unsafe{std::slice::from_raw_parts(r.cat.as_ptr().cast::<u8>(),r.cat.len()*2)};
                                            let features=ooc_turn(&r.sec,cat,&numeric,words(&r.cls_tok),&r.cls_kind);
                                            if let Some(a)=policy.choose(&features,&mut scratch,ocut,g.ooc_bag.get_or_insert_with(Default::default),&mut ooc_opt) {
                                                step=g.step(Some(a));local.fetch_add(1,Ordering::Relaxed);ooc_count.fetch_add(1,Ordering::Relaxed);continue;
                                            }
                                        }
                                    }
                                    push_direct(&mut job.bytes,&r,&numeric);return true
                                }
                                Step::Terminal(end)=>{
                                    let result=serde_json::json!({"seed":g.seed,"won":end.won,"outcome":end.outcome,
                                        "decisions":g.decisions,"action_hash":format!("{:016x}",g.hash)}).to_string();
                                    if tx.send(Finished::End(result)).is_err(){return false;}
                                    let i=next.fetch_add(1,Ordering::Relaxed);
                                    if i>=count{return false}
                                    *g=Lane::new(start+i as i64,character,plain,lazy,lazy_preview);step=g.step(None);
                                }
                            }}
                        });
                            job.choices.clear();
                            if tx.send(Finished::Job(job)).is_err() {
                                break;
                            }
                        }
                        Ok(())
                    },
                ));
                match run {
                    Ok(Ok(())) => (),
                    Ok(Err(e)) => {
                        let _ = tx.send(Finished::Failure(e));
                    }
                    Err(_) => {
                        let _ = tx.send(Finished::Failure("simulation worker panicked".into()));
                    }
                }
            });
            handles.push(handle);
        }
        drop(tx);
        Ok(Self {
            pool,
            workers: handles,
            rx,
            output: Vec::new(),
            batch: Vec::new(),
            pending: VecDeque::new(),
            chunk_count,
            live: 0,
            results: Vec::new(),
            error: CString::default(),
            ordered: false,
            snapshot: Vec::new(),
            can_restore: count == lanes,
            local,
            routing,
            margin,
            tiny_margin,
            ooc_cut,
            ooc_count,
            nonblocking,
        })
    }
    fn receive(&mut self, msg: Finished) -> Result<(), String> {
        match msg {
            Finished::End(v) => self.results.push(v),
            Finished::Failure(e) => return Err(e),
            Finished::Job(j) => {
                if j.games.is_empty() {
                    self.chunk_count -= 1;
                } else {
                    self.pending.push_back(j);
                }
            }
        }
        Ok(())
    }
    fn pull(&mut self, target: usize, minimum: usize, delay_us: u64) -> Result<usize, String> {
        if !self.batch.is_empty() {
            return Err("previous decisions still pending".into());
        }
        self.output.clear();
        self.live = 0;
        let start = Instant::now();
        loop {
            while let Some(j) = self.pending.pop_front() {
                self.live += j.games.len();
                self.batch.push(j);
                if self.live >= target {
                    break;
                }
            }
            if self.live >= target || self.batch.len() == self.chunk_count {
                break;
            }
            let msg = if self.live < minimum {
                if self.nonblocking {
                    match self
                        .rx
                        .recv_timeout(Duration::from_millis(10).saturating_sub(start.elapsed()))
                    {
                        Ok(x) => x,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            if self.live == 0 {
                                return Ok(usize::MAX);
                            } else {
                                break;
                            }
                        }
                        Err(_) => return Err("worker channel closed".into()),
                    }
                } else {
                    self.rx.recv().map_err(|_| "worker channel closed")?
                }
            } else {
                match self.rx.try_recv() {
                    Ok(x) => x,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        return Err("worker channel closed".into())
                    }
                    Err(mpsc::TryRecvError::Empty) => {
                        let left = Duration::from_micros(delay_us).saturating_sub(start.elapsed());
                        if left.is_zero() {
                            break;
                        }
                        match self.rx.recv_timeout(left) {
                            Ok(x) => x,
                            Err(mpsc::RecvTimeoutError::Timeout) => break,
                            Err(_) => return Err("worker channel closed".into()),
                        }
                    }
                }
            };
            self.receive(msg)?;
        }
        if self.ordered {
            self.batch.sort_by_key(|j| j.games[0].seed);
        }
        let bytes = self.batch.iter().map(|j| j.bytes.len()).sum();
        self.output.reserve(bytes);
        for j in &self.batch {
            self.output.extend_from_slice(&j.bytes);
        }
        Ok(self.live)
    }
    fn park(&mut self) -> Result<(), String> {
        if !self.batch.is_empty() {
            return Err("finish the issued batch before parking".into());
        }
        while self.pending.len() < self.chunk_count {
            let msg = self.rx.recv().map_err(|_| "worker closed during park")?;
            self.receive(msg)?;
        }
        Ok(())
    }
    fn checkpoint(&mut self, k: usize) -> Result<usize, String> {
        if !self.can_restore {
            return Err("checkpoints require a fixed set of seeds".into());
        }
        self.park()?;
        if k == usize::MAX {
            self.pending
                .make_contiguous()
                .sort_by_key(|j| j.games[0].seed);
            self.snapshot = self.pending.iter().cloned().collect();
        } else {
            if self.snapshot.is_empty() {
                return Err("empty checkpoint".into());
            }
            self.ooc_count.store(0, Ordering::Relaxed);
            self.local.store(0, Ordering::Relaxed);
            self.routing.store(true, Ordering::Relaxed);
            self.pending = self.snapshot.iter().cloned().collect();
            self.chunk_count = self.pending.len();
            self.results.clear();
            for job in &mut self.pending {
                for g in &mut job.games {
                    g.stop_at = if k == 0 { usize::MAX } else { g.decisions + k };
                }
            }
        }
        Ok(self.pending.iter().map(|j| j.games.len()).sum())
    }
    fn apply(&mut self, actions: &[u32]) -> Result<(), String> {
        if self.live != actions.len() || self.batch.is_empty() {
            return Err("incorrect number of decisions".into());
        }
        let mut offset = 0;
        for j in &mut self.batch {
            let a = &actions[offset..offset + j.games.len()];
            offset += j.games.len();
            for (&choice, game) in a.iter().zip(j.games.iter()) {
                if choice as usize >= game.offered {
                    return Err("invalid model choice".into());
                }
                j.choices.push(choice as usize);
            }
        }
        self.pool.post(self.batch.drain(..));
        self.live = 0;
        Ok(())
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        self.pool.stop();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
#[no_mangle]
pub unsafe extern "C" fn spire_open(
    path: *const c_char,
    seed: i64,
    count: usize,
    lanes: usize,
    workers: usize,
    chunk: usize,
) -> *mut std::ffi::c_void {
    std::panic::catch_unwind(|| {
        let name = CStr::from_ptr(path).to_string_lossy();
        Engine::create(
            &name, seed, count, lanes, workers, chunk, None, None, None, None, false,
        )
        .map(|r| Box::into_raw(Box::new(r)).cast())
        .unwrap_or(std::ptr::null_mut())
    })
    .unwrap_or(std::ptr::null_mut())
}
#[no_mangle]
pub unsafe extern "C" fn spire_pull(
    ctx: *mut std::ffi::c_void,
    target: usize,
    min: usize,
    wait: u64,
    data: *mut *const u8,
    size: *mut usize,
) -> i32 {
    let r = &mut *ctx.cast::<Engine>();
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| r.pull(target, min, wait))) {
        Ok(Ok(n)) if n == usize::MAX => -4,
        Ok(Ok(n)) => {
            *data = r.output.as_ptr();
            *size = r.output.len();
            n as i32
        }
        Ok(Err(e)) => {
            r.error = CString::new(e).unwrap_or_default();
            -1
        }
        Err(_) => -2,
    }
}
#[no_mangle]
pub unsafe extern "C" fn spire_apply(ctx: *mut std::ffi::c_void, a: *const u32, n: usize) -> i32 {
    let r = &mut *ctx.cast::<Engine>();
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        r.apply(std::slice::from_raw_parts(a, n))
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            r.error = CString::new(e).unwrap_or_default();
            -1
        }
        Err(_) => -2,
    }
}
#[no_mangle]
pub unsafe extern "C" fn spire_error(ctx: *mut std::ffi::c_void) -> *const c_char {
    (*ctx.cast::<Engine>()).error.as_ptr()
}
#[no_mangle]
pub unsafe extern "C" fn spire_results(
    ctx: *mut std::ffi::c_void,
    buf: *mut u8,
    cap: usize,
) -> usize {
    let r = &mut *ctx.cast::<Engine>();
    let text = r.results.join("\n");
    if cap >= text.len() && !buf.is_null() {
        std::ptr::copy_nonoverlapping(text.as_ptr(), buf, text.len());
    }
    text.len()
}
#[no_mangle]
pub unsafe extern "C" fn spire_close(ctx: *mut std::ffi::c_void) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx.cast::<Engine>()));
    }
}

#[no_mangle]
pub unsafe extern "C" fn spire_open_at(
    path: *const c_char,
    seed: i64,
    lanes: usize,
    workers: usize,
    chunk: usize,
    opening: *const c_char,
) -> *mut std::ffi::c_void {
    std::panic::catch_unwind(|| {
        let name = CStr::from_ptr(path).to_string_lossy();
        let b = CStr::from_ptr(opening).to_string_lossy();
        Engine::create(
            &name,
            seed,
            lanes,
            lanes,
            workers,
            chunk,
            Some(&b),
            None,
            None,
            None,
            false,
        )
        .map(|r| Box::into_raw(Box::new(r)).cast())
        .unwrap_or(std::ptr::null_mut())
    })
    .unwrap_or(std::ptr::null_mut())
}
#[no_mangle]
pub unsafe extern "C" fn spire_checkpoint(ctx: *mut std::ffi::c_void, k: usize) -> i32 {
    let r = &mut *ctx.cast::<Engine>();
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| r.checkpoint(k))) {
        Ok(Ok(n)) => n as i32,
        Ok(Err(e)) => {
            r.error = CString::new(e).unwrap_or_default();
            -1
        }
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn spire_open_hybrid(
    path: *const c_char,
    seed: i64,
    count: usize,
    lanes: usize,
    workers: usize,
    chunk: usize,
    opening: *const c_char,
    weights: *const c_char,
    margin: f32,
) -> *mut std::ffi::c_void {
    std::panic::catch_unwind(|| {
        let model = CStr::from_ptr(path).to_string_lossy();
        let prefix = (!opening.is_null()).then(|| CStr::from_ptr(opening).to_string_lossy());
        let quick = CStr::from_ptr(weights).to_string_lossy();
        Engine::create(
            &model,
            seed,
            count,
            lanes,
            workers,
            chunk,
            prefix.as_deref(),
            Some((&quick, margin)),
            None,
            None,
            false,
        )
        .map(|r| Box::into_raw(Box::new(r)).cast())
        .unwrap_or(std::ptr::null_mut())
    })
    .unwrap_or(std::ptr::null_mut())
}
#[no_mangle]
pub unsafe extern "C" fn spire_local_count(ctx: *mut std::ffi::c_void) -> u64 {
    (&*ctx.cast::<Engine>()).local.load(Ordering::Relaxed)
}

#[no_mangle]
pub unsafe extern "C" fn spire_set_margin(ctx: *mut std::ffi::c_void, v: f32) {
    (&*ctx.cast::<Engine>())
        .margin
        .store(v.to_bits(), Ordering::Relaxed);
}

#[no_mangle]
pub unsafe extern "C" fn spire_open_cascade(
    path: *const c_char,
    seed: i64,
    count: usize,
    lanes: usize,
    workers: usize,
    chunk: usize,
    opening: *const c_char,
    bigpath: *const c_char,
    margin: f32,
    smallpath: *const c_char,
    smallmargin: f32,
) -> *mut std::ffi::c_void {
    std::panic::catch_unwind(|| {
        let model = CStr::from_ptr(path).to_string_lossy();
        let prefix = (!opening.is_null()).then(|| CStr::from_ptr(opening).to_string_lossy());
        let big = (!bigpath.is_null()).then(|| CStr::from_ptr(bigpath).to_string_lossy());
        let small = (!smallpath.is_null()).then(|| CStr::from_ptr(smallpath).to_string_lossy());
        Engine::create(
            &model,
            seed,
            count,
            lanes,
            workers,
            chunk,
            prefix.as_deref(),
            big.as_deref().map(|p| (p, margin)),
            small.as_deref().map(|p| (p, smallmargin)),
            None,
            false,
        )
        .map(|r| Box::into_raw(Box::new(r)).cast())
        .unwrap_or(std::ptr::null_mut())
    })
    .unwrap_or(std::ptr::null_mut())
}
#[no_mangle]
pub unsafe extern "C" fn spire_set_tiny_margin(ctx: *mut std::ffi::c_void, v: f32) {
    (&*ctx.cast::<Engine>())
        .tiny_margin
        .store(v.to_bits(), Ordering::Relaxed);
}

#[no_mangle]
pub unsafe extern "C" fn spire_open_profiles(
    path: *const c_char,
    seed: i64,
    count: usize,
    lanes: usize,
    workers: usize,
    chunk: usize,
    opening: *const c_char,
    bigpath: *const c_char,
    margin: f32,
    smallpath: *const c_char,
    smallmargin: f32,
    oocpath: *const c_char,
    oocmargin: f32,
    timed: i32,
) -> *mut std::ffi::c_void {
    std::panic::catch_unwind(|| {
        let model = CStr::from_ptr(path).to_string_lossy();
        let p = |v: *const c_char| {
            if v.is_null() {
                None
            } else {
                Some(CStr::from_ptr(v).to_string_lossy())
            }
        };
        let prefix = p(opening);
        let big = p(bigpath);
        let small = p(smallpath);
        let ooc = p(oocpath);
        Engine::create(
            &model,
            seed,
            count,
            lanes,
            workers,
            chunk,
            prefix.as_deref(),
            big.as_deref().map(|s| (s, margin)),
            small.as_deref().map(|s| (s, smallmargin)),
            ooc.as_deref().map(|s| (s, oocmargin)),
            timed != 0,
        )
        .map(|r| Box::into_raw(Box::new(r)).cast())
        .unwrap_or(std::ptr::null_mut())
    })
    .unwrap_or(std::ptr::null_mut())
}
#[no_mangle]
pub unsafe extern "C" fn spire_set_ooc_margin(ctx: *mut std::ffi::c_void, v: f32) {
    (&*ctx.cast::<Engine>())
        .ooc_cut
        .store(v.to_bits(), Ordering::Relaxed);
}
#[no_mangle]
pub unsafe extern "C" fn spire_ooc_count(ctx: *mut std::ffi::c_void) -> u64 {
    (&*ctx.cast::<Engine>()).ooc_count.load(Ordering::Relaxed)
}

#[cfg(record_profile)]
extern "C" {
    fn __llvm_profile_write_file() -> i32;
}
#[cfg(record_profile)]
#[no_mangle]
pub unsafe extern "C" fn spire_profile_flush() -> i32 {
    __llvm_profile_write_file()
}
