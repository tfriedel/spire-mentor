# Parallel Ironclad A10 runner

This optional Windows x64 runner batches real Ironclad decisions from independent Rust simulations and scores the legal actions with the released Instinct weights. The tested GPU is an RTX 3060 Laptop (SM 8.6). The full policy uses the published model for every decision.

## Build and run

Use an x64 Visual Studio developer shell with Rust 1.99.1, Git, CUDA 11.8 (`CUDA_PATH`) and Python 3.11. Use a separate CUTLASS checkout at `f7b19de32c5d1f3cedfc735c2849f12b537522ee`. From the repository root:

```powershell
python scripts/fetch_weights.py --net ironclad
$runner = (Resolve-Path scripts/instinct-throughput).Path
$cutlass = (Resolve-Path ../cutlass).Path
git -C $cutlass apply (Join-Path $runner 'src/fused_gate/fp32-epilogue.patch')
& (Join-Path $runner 'build-windows.ps1') -CutlassPath $cutlass
uv run --no-project --python 3.11 --with cupy-cuda11x==13.6.0 --with numpy==2.2.6 scripts/instinct-throughput/run.py --runs 48
```

Each call creates a new results directory. A complete run records per-seed outcomes, decisions and action-sequence hashes. Use `--runs 3000 --benchmark-seconds 6` for a short opening throughput window. `--weights` and `--engine` can point to an existing Ironclad E2EW file and a locally built simulator DLL.

The original laptop benchmark used a CPU-specific Rust build with thin LTO, eight codegen units and a local optimization profile. To use a separately tuned Rust build with these GPU kernels, pass `-EngineDll` to the build script.

For local experiments with a distilled combat policy, supply `--policy rollout --combat-weights PATH`. The optional `sprint` mode also takes `--auxiliary-weights PATH`. These parameters are separate from the upstream Instinct weights. Output reports local and GPU decisions separately.
