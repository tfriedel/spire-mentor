"""Run the published Ironclad Instinct network against independent Rust simulations."""
import argparse
import json
import os
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = HERE.parents[1] / "sts2-pycli" / "data" / "e2e" / "ironclad_e2e_d9000_ema0999.e2ew"


def configure_gpu():
    import peak_packed as policy
    import policy_pool_bounds
    from policy_attention import build
    from policy_norm256 import add_and_normalize, normalize

    policy.base.norm = normalize
    policy.residual_norm = add_and_normalize
    policy.ragged_attn = build(16, True, 128)
    policy.extra_math = policy_pool_bounds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=int, help="Number of consecutive game seeds")
    p.add_argument("--seed", type=int, default=961507000)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--engine", type=Path, default=HERE / "spire_perf.dll")
    p.add_argument("--policy", choices=("full", "selective", "rollout", "sprint"), default="full")
    p.add_argument("--combat-weights", type=Path, help="Optional distilled combat policy parameters")
    p.add_argument("--auxiliary-weights", type=Path, help="Additional parameters for the sprint policy")
    p.add_argument("--benchmark-seconds", type=int, help="Measure a live opening window after warmup")
    p.add_argument("--output", type=Path, help="A new directory for this run")
    args = p.parse_args()
    settings = json.loads((HERE / "settings.json").read_text(encoding="utf8"))
    settings = {**settings, **settings["policies"].get(args.policy, {}), "policies": {}}
    count = args.runs if args.runs is not None else (settings["lanes"] if args.benchmark_seconds else 1000)
    if count < 1 or (args.benchmark_seconds is not None and args.benchmark_seconds < 1):
        p.error("run count and benchmark length must be positive")

    settings["engine"] = str(args.engine.resolve())
    settings["weights"] = str(args.weights.resolve())
    os.environ["SPIRE_INSTINCT_WEIGHTS"] = settings["weights"]
    files = [args.engine, args.weights]
    if args.policy != "full":
        combat = args.combat_weights or HERE / settings["combat_weights"]
        settings["combat_weights"] = str(combat.resolve())
        files.append(combat)
    if args.policy == "sprint":
        auxiliary = args.auxiliary_weights or HERE / settings["auxiliary_weights"]
        settings["auxiliary_weights"] = str(auxiliary.resolve())
        files.append(auxiliary)
    for path in files:
        if not path.is_file():
            p.error(f"file not found: {path}")

    from native_runtime import play
    output = args.output or HERE / "runs" / (time.strftime("%Y%m%d-%H%M%S") + "-" + str(os.getpid()))
    result = play(output, args.seed, count, settings, args.policy, args.benchmark_seconds, configure_gpu)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
