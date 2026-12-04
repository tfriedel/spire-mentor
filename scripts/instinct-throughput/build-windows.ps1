param(
    [Parameter(Mandatory=$true)][string]$CutlassPath,
    [string]$EngineDll
)
$ErrorActionPreference = 'Stop'
$cutlass = (Resolve-Path -LiteralPath $CutlassPath).Path
$rustProject = (Resolve-Path (Join-Path $PSScriptRoot '../../sts2-rs')).Path
$patch = Join-Path $PSScriptRoot 'src/fused_gate/fp32-epilogue.patch'
& git -C $cutlass apply --reverse --check $patch
if ($LASTEXITCODE) { throw 'Apply the bundled CUTLASS epilogue patch to the pinned CUTLASS source first.' }

if (!$EngineDll) {
    Push-Location -LiteralPath $rustProject
    try {
        & cargo build --locked --release --target x86_64-pc-windows-msvc -p sts2-e2e --features sts2-core/mimalloc --example spire_perf
        if ($LASTEXITCODE) { throw 'Rust simulator build failed.' }
        $metadata = & cargo metadata --no-deps --format-version 1 | ConvertFrom-Json
        $EngineDll = Join-Path $metadata.target_directory 'x86_64-pc-windows-msvc/release/examples/spire_perf.dll'
    } finally {
        Pop-Location
    }
}
Copy-Item -LiteralPath $EngineDll -Destination (Join-Path $PSScriptRoot 'spire_perf.dll') -Force
Push-Location -LiteralPath $PSScriptRoot
try {
    & rustc --edition 2021 --crate-name sparse_parse --crate-type cdylib -C opt-level=3 --cfg sparse_packets src/peak_parse.rs -o sparse_parse.dll
    if ($LASTEXITCODE) { throw 'Sparse observation decoder build failed.' }
    $flags = @('-std=c++17','-arch=sm_86','-O3','--shared','--expt-relaxed-constexpr',
               '-I', (Join-Path $cutlass 'include'), '-I', (Join-Path $cutlass 'tools/util/include'))
    $kernels = @(
        @('src/fused_gate/gate.cu', 'spire_gate.dll', 'examples/45_dual_gemm'),
        @('src/native_runtime/range_attention.cu', 'spire_attention.dll', 'examples/41_fused_multi_head_attention'),
        @('src/native_runtime/numeric_fusion.cu', 'spire_numeric.dll', 'include'),
        @('src/native_runtime/gemm_norm.cu', 'spire_gemm_norm.dll', 'include')
    )
    foreach ($kernel in $kernels) {
        & nvcc @flags -I (Join-Path $cutlass $kernel[2]) $kernel[0] -o $kernel[1]
        if ($LASTEXITCODE) { throw "CUDA build failed for $($kernel[0])." }
    }
} finally {
    Pop-Location
}
