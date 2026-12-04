"""Run independent games through a shared native worker pool and one GPU policy."""
import ctypes as ct
from contextlib import contextmanager
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PTR = ct.c_void_p
SIZE = ct.c_size_t


class Runtime:
    def __init__(self, weights, start, count, lanes, workers, chunk, quick_file=None, threshold=0.0,
                 engine="spire_runtime.dll", tiny_file=None, tiny_margin=0.0,
                 auxiliary_file=None, auxiliary_margin=0.0, poll=False, opening=None):
        lib = ct.CDLL(str(ROOT / engine))
        self.lib = lib
        self.stop_local = []
        if poll:
            for weights_file, name in ((quick_file, "spire_set_margin"),
                                       (tiny_file, "spire_set_tiny_margin"),
                                       (auxiliary_file, "spire_set_ooc_margin")):
                if weights_file is not None:
                    setter = getattr(lib, name)
                    setter.argtypes = [PTR, ct.c_float]
                    setter.restype = None
                    self.stop_local.append(setter)
        lib.spire_open.argtypes = [ct.c_char_p, ct.c_int64, SIZE, SIZE, SIZE, SIZE]
        lib.spire_open.restype = PTR
        lib.spire_open_hybrid.argtypes = [*lib.spire_open.argtypes, ct.c_char_p, ct.c_char_p, ct.c_float]
        lib.spire_open_hybrid.restype = PTR
        lib.spire_pull.argtypes = [PTR, SIZE, SIZE, ct.c_uint64, ct.POINTER(PTR), ct.POINTER(SIZE)]
        lib.spire_pull.restype = ct.c_int
        lib.spire_apply.argtypes = [PTR, PTR, SIZE]
        lib.spire_apply.restype = ct.c_int
        lib.spire_error.argtypes = [PTR]
        lib.spire_error.restype = ct.c_char_p
        lib.spire_results.argtypes = [PTR, PTR, SIZE]
        lib.spire_results.restype = SIZE
        lib.spire_local_count.argtypes = [PTR]
        lib.spire_local_count.restype = ct.c_uint64
        lib.spire_close.argtypes = [PTR]
        lib.spire_close.restype = None
        args = (str(weights).encode(), start, count, lanes, workers, chunk)
        if tiny_file is not None or auxiliary_file is not None or opening is not None:
            lib.spire_open_profiles.argtypes = [
                *lib.spire_open.argtypes, ct.c_char_p, ct.c_char_p, ct.c_float,
                ct.c_char_p, ct.c_float, ct.c_char_p, ct.c_float, ct.c_int,
            ]
            lib.spire_open_profiles.restype = PTR
            def path(value):
                return str(value).encode() if value is not None else None
            self.ctx = lib.spire_open_profiles(*args, path(opening), path(quick_file), threshold,
                                               path(tiny_file), tiny_margin, path(auxiliary_file),
                                               auxiliary_margin, int(poll))
        elif quick_file is not None:
            self.ctx = lib.spire_open_hybrid(*args, None, str(quick_file).encode(), threshold)
        else:
            self.ctx = lib.spire_open(*args)
        if not self.ctx:
            raise RuntimeError("could not initialize the native simulator and its policy weights")

    def _check(self, code):
        if code < 0:
            detail = self.lib.spire_error(self.ctx)
            raise RuntimeError(detail.decode(errors="replace") if detail else f"native simulator error {code}")
        return code

    def next_batch(self, target, minimum, wait_us):
        ptr, length = PTR(), SIZE()
        n = self.lib.spire_pull(self.ctx, target, minimum, wait_us, ct.byref(ptr), ct.byref(length))
        if n == -4:
            return None, -1
        self._check(n)
        if not n:
            return None, 0
        # The native buffer is owned by this context until the next pull.
        return (ct.c_ubyte * length.value).from_address(ptr.value), n

    def deliver(self, actions):
        data = np.ascontiguousarray(actions, dtype=np.uint32)
        self._check(self.lib.spire_apply(self.ctx, data.ctypes.data, len(data)))

    def local_decisions(self):
        return int(self.lib.spire_local_count(self.ctx))

    def checkpoint(self, further_steps=None):
        checkpoint = self.lib.spire_checkpoint
        checkpoint.argtypes = [PTR, SIZE]
        checkpoint.restype = ct.c_int
        return self._check(checkpoint(self.ctx, SIZE(-1).value if further_steps is None else further_steps))

    def finished_games(self):
        size = self.lib.spire_results(self.ctx, None, 0)
        data = ct.create_string_buffer(size + 1)
        if self.lib.spire_results(self.ctx, data, size) != size:
            raise RuntimeError("native game results changed after completion")
        return sorted((json.loads(row) for row in data.raw[:size].splitlines()), key=lambda row: row["seed"])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.ctx:
            # Return each lane to the host at its next choice when a timed window closes.
            # A CPU-only lane can otherwise keep drawing new seeds from a much larger run.
            for setter in self.stop_local:
                setter(self.ctx, float("inf"))
            self.lib.spire_close(self.ctx)
            self.ctx = None


@contextmanager
def submit_priority(level):
    ctl = ct.WinDLL("kernel32", use_last_error=True)
    thread = ct.c_void_p(-2)
    previous = ctl.GetThreadPriority(thread)
    changed = level != previous and ctl.SetThreadPriority(thread, level)
    try:
        yield
    finally:
        if changed:
            ctl.SetThreadPriority(thread, previous)


def load_gpu(settings, configure):
    if configure:
        configure()
    import packet_host as host
    from policy_backbone import load_encoder
    from policy_fused_gate import load_gate
    from policy_sparse import packet_options_for

    options = packet_options_for(host.layout, host.native.dll)
    projection = None
    if settings.get("fused_projection") and host.cp.cuda.Device().compute_capability == "86":
        from policy_projection import Projection
        projection = Projection()
        options["packet_embedding"] = projection
    options.update(fused_gate=load_gate(), backbone=load_encoder(projection))
    return host, options, projection


def play(output, start, count, settings, policy_mode="full", benchmark_seconds=None, prepare_gpu=None):
    if count < 1 or (benchmark_seconds is not None and benchmark_seconds <= 0):
        raise ValueError("positive seed count and measurement duration required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    settings = {**settings, **settings.get("policies", {}).get(policy_mode, {})}
    lanes = min(count, settings["lanes"])
    workers = settings["workers"]
    chunk = min(lanes, settings["chunk"])
    target = min(lanes, settings["target"])
    minimum = min(target, settings["minimum"])
    if min(workers, chunk, target, minimum) <= 0 or settings["wait_us"] < 0:
        raise ValueError("invalid native batching settings")
    modes = {"full", "selective", "rollout", "sprint"}
    if policy_mode not in modes:
        raise ValueError(f"unknown policy mode {policy_mode}")
    engine = settings.get("engine", "spire_runtime.dll")
    quick = ROOT / settings.get("combat_weights", "combat_rollout.bin") if policy_mode != "full" else None
    auxiliary = ROOT / settings["auxiliary_weights"] if "auxiliary_weights" in settings else None
    threshold = settings.get("combat_margin", settings["selective_margin"] if policy_mode == "selective" else 0.0)
    auxiliary_margin = settings.get("auxiliary_margin", 0.0)
    gpu_state = None if settings.get("lazy_gpu") else load_gpu(settings, prepare_gpu)
    sent = batches = 0
    mark = None
    began = time.perf_counter()
    with submit_priority(settings.get("host_priority", 0)), Runtime(
                 Path(settings["weights"]), start, count, lanes, workers, chunk, quick, threshold, engine,
                 auxiliary_file=auxiliary, auxiliary_margin=auxiliary_margin,
                 poll=benchmark_seconds is not None) as env:
        if benchmark_seconds is None:
            mark = (began, 0, 0, 0)
        while True:
            packet, n = env.next_batch(target, minimum, settings["wait_us"])
            now = time.perf_counter()
            if mark is None:
                local = env.local_decisions()
                if sent + local >= 12 * lanes:
                    mark = (now, sent, local, batches)
            if not n or (benchmark_seconds is not None and mark is not None and now >= mark[0]+benchmark_seconds):
                break
            if n < 0:
                continue
            if gpu_state is None:
                gpu_state = load_gpu(settings, prepare_gpu)
            host, options, _ = gpu_state
            scores, splits, _ = host.policy.infer(packet, n, True, **options)
            env.deliver(host.native.choose(scores, splits))
            sent += n
            batches += 1
            if mark is None:
                local = env.local_decisions()
                if sent + local >= 12 * lanes:
                    mark = (time.perf_counter(), sent, local, batches)
        if mark is None:
            raise ValueError("games completed before the short benchmark finished warming up")
        local = env.local_decisions() - mark[2]
        elapsed = time.perf_counter() - mark[0]
        gpu = sent - mark[1]
        total = gpu + local
        options = gpu_state[1] if gpu_state else {}
        result = dict(measurement="live_decision_window" if benchmark_seconds else "complete_games",
                      wall_s=elapsed, decisions=total, decisions_per_s=total/elapsed,
                      gpu_decisions=gpu, local_decisions=local, batches=batches-mark[3],
                      policy_mode=policy_mode, seed=start, lanes=lanes, cpu_workers=workers,
                      chunk=chunk, target_batch=target, minimum_batch=minimum,
                      cpu_host=engine, fused_gate=options.get("fused_gate") is not None,
                      packed_attention=options.get("backbone") is not None,
                      fused_projection=bool(gpu_state and gpu_state[2] is not None))
        if benchmark_seconds is None:
            games = env.finished_games()
            if (len(games) != count or any(g["seed"] != start+i for i,g in enumerate(games))
                    or sum(g["decisions"] for g in games) != total):
                raise RuntimeError("incomplete native game accounting")
            (output/"runs.jsonl").write_text("".join(json.dumps(g)+"\n" for g in games),encoding="utf8")
            result.update(count=count, wins=sum(g["won"] for g in games), runs_per_min=count*60/elapsed)
    (output/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    return result
