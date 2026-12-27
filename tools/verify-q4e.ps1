param(
    [ValidateSet("build", "fast", "ctest", "real", "decode", "all")]
    [string]$Tier = "ctest",
    [string[]]$Targets = @(),
    [string]$BuildDir = "build-aot",
    [string]$Model = "",
    [int]$CpuJobs = 8,
    [string]$OneApiStack = "oneapi-2026.2",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
. (Join-Path $RepoRoot "tools/common/ToolchainEnv.ps1")
Set-Location $RepoRoot

function Resolve-RepoPath {
    param([string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) { return $Path }
    return (Join-Path $RepoRoot $Path)
}

function Resolve-RequiredModelDir {
    param([string]$TierLabel)
    $candidate = $Model
    if ([string]::IsNullOrWhiteSpace($candidate)) {
        $candidate = $env:AILA_QWEN4EXP_MODEL_DIR
    }
    if ([string]::IsNullOrWhiteSpace($candidate)) {
        throw "$TierLabel tier requires a model directory. Pass -Model <path> or set AILA_QWEN4EXP_MODEL_DIR."
    }
    $resolved = Resolve-RepoPath $candidate
    if (-not (Test-Path -LiteralPath $resolved -PathType Container)) {
        throw "$TierLabel tier requires model directory at '$resolved'"
    }
    return $resolved
}

$BuildDirPath = Resolve-RepoPath $BuildDir

# ---------------------------------------------------------------------------
# 1. Standardized SYCL / Level Zero Runtime Environment
# ---------------------------------------------------------------------------
# SYCL_CACHE_PERSISTENT=1 still crashes sycl9.dll (0xC0000005) on oneAPI 2026.2
# even after oneDNN removal; keep forced off and use -DAILA_SYCL_AOT_DG2=ON
# (DG2 AOT compilation) to eliminate cold JIT overhead.
if ($env:AILA_KEEP_SYCL_CACHE_PERSISTENT -ne "1") {
    $env:SYCL_CACHE_PERSISTENT = "0"
}
$env:UR_L0_USE_COPY_ENGINE = "1"
$env:SYCL_PI_LEVEL_ZERO_USE_COPY_ENGINE = "1"
$env:UR_L0_USE_IMMEDIATE_COMMANDLISTS = "0"
$env:SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS = "0"
$env:SYCL_UR_USE_LEVEL_ZERO_V2 = "0"
$env:UR_L0_BATCH_SIZE = "64"
$env:SYCL_PI_LEVEL_ZERO_BATCH_SIZE = "64"

function Invoke-IncrementalBuild {
    param([string[]]$BuildTargets)
    $null = Import-AilaOneApiEnvironment -RepoRoot $RepoRoot -StackName $OneApiStack

    $BuildTargets = @($BuildTargets | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
    $buildArgs = @('--build', $BuildDirPath)
    if ($BuildTargets.Count -gt 0) {
        $buildArgs += '--target'
        $buildArgs += $BuildTargets
    }
    Write-Host "[Verify] Building targets: $(if ($BuildTargets.Count -gt 0) { $BuildTargets -join ', ' } else { '<ALL>' })" -ForegroundColor Cyan
    & cmake @buildArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Incremental build failed with exit code $LASTEXITCODE"
    }
}

function Invoke-Step {
    param(
        [string]$Name,
        [scriptblock]$Action
    )
    Write-Host "`n======================================================================" -ForegroundColor DarkGray
    Write-Host "  [STEP] $Name" -ForegroundColor Yellow
    Write-Host "======================================================================" -ForegroundColor DarkGray
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $Action | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw "Step '$Name' failed with exit code $LASTEXITCODE"
    }
    $sw.Stop()
    Write-Host ("  [PASS] {0} ({1:N1} s)" -f $Name, $sw.Elapsed.TotalSeconds) -ForegroundColor Green
    return [pscustomobject]@{
        Step    = $Name
        Seconds = [math]::Round($sw.Elapsed.TotalSeconds, 2)
        Status  = "PASS"
    }
}

$fastTargets = @(
    "AilaBnb4BitLinearKernelTests",
    "AilaGdnChunkTests",
    "AilaMoeExpertXmxTests",
    "AilaQwen4ExpHostArenaTests",
    "AilaQwen4ExpArenaVerifyTests",
    "AilaQwen4ExpExpertReaderTests"
)

$realTargets = @(
    "Aila",
    "AilaQwen4ExpModuleTests",
    "AilaQwen4ExpToleranceTests"
)

if (-not $SkipBuild) {
    if ($Targets.Count -gt 0) {
        Invoke-IncrementalBuild -BuildTargets $Targets
    } elseif ($Tier -in @("build", "ctest", "all")) {
        Invoke-IncrementalBuild -BuildTargets @()
    } elseif ($Tier -eq "fast") {
        Invoke-IncrementalBuild -BuildTargets $fastTargets
    } elseif ($Tier -eq "real") {
        Invoke-IncrementalBuild -BuildTargets $realTargets
    } elseif ($Tier -eq "decode") {
        Invoke-IncrementalBuild -BuildTargets @("Aila")
    }
}

if ($Tier -eq "build") {
    exit 0
}

$results = @()

if ($Tier -eq "fast") {
    $results += Invoke-Step "Bnb4BitLinear Kernel Tests" {
        & (Join-Path $BuildDirPath "AilaBnb4BitLinearKernelTests.exe")
    }
    $results += Invoke-Step "GDN Chunk Unit & Scan Parity Tests" {
        & (Join-Path $BuildDirPath "AilaGdnChunkTests.exe") --all
    }
    $results += Invoke-Step "MoE Expert XMX Pipeline Tests" {
        & (Join-Path $BuildDirPath "AilaMoeExpertXmxTests.exe")
    }
    $results += Invoke-Step "HostArena & ArenaVerify & ExpertReader Tests" {
        & (Join-Path $BuildDirPath "AilaQwen4ExpHostArenaTests.exe")
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & (Join-Path $BuildDirPath "AilaQwen4ExpArenaVerifyTests.exe")
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & (Join-Path $BuildDirPath "AilaQwen4ExpExpertReaderTests.exe")
    }
}

if ($Tier -in @("ctest", "all")) {
    $results += Invoke-Step "Bnb4BitLinear Kernel Tests" {
        & (Join-Path $BuildDirPath "AilaBnb4BitLinearKernelTests.exe")
    }
    $results += Invoke-Step "CTest qwen4_exp Suite" {
        ctest --test-dir $BuildDirPath -L qwen4_exp -j $CpuJobs --output-on-failure
    }
    $results += Invoke-Step "CTest cpu|abi Fast CI Suite (-j $CpuJobs)" {
        ctest --test-dir $BuildDirPath -L "cpu|abi" -j $CpuJobs --output-on-failure
    }
}

if ($Tier -in @("real", "all")) {
    $resolvedModel = Resolve-RequiredModelDir -TierLabel "Real-model"
    $results += Invoke-Step "Real-Model Module Checks (--real-model)" {
        $prevModel = $env:AILA_QWEN4EXP_MODEL_DIR
        try {
            $env:AILA_QWEN4EXP_MODEL_DIR = $resolvedModel
            & (Join-Path $BuildDirPath "AilaQwen4ExpModuleTests.exe") --real-model
        } finally {
            if ($null -eq $prevModel) {
                Remove-Item Env:\AILA_QWEN4EXP_MODEL_DIR -ErrorAction SilentlyContinue
            } else {
                $env:AILA_QWEN4EXP_MODEL_DIR = $prevModel
            }
        }
    }
    $results += Invoke-Step "Real-Model Tolerance & E2E Generation (--model)" {
        & (Join-Path $BuildDirPath "AilaQwen4ExpToleranceTests.exe") --model $resolvedModel
    }
    $results += Invoke-Step "Real-Model Preset & Interior Checkpoint (--preset-model)" {
        & (Join-Path $BuildDirPath "AilaQwen4ExpToleranceTests.exe") --preset-model $resolvedModel
    }
    $results += Invoke-Step "Real-Model Prefill Benchmark (7764 tokens, chunk 8192)" {
        pwsh -NoProfile -File "$RepoRoot\tools\prefill-bench.ps1" -Tokens @(7878) -Chunk 8192 -Model $resolvedModel -Exe (Join-Path $BuildDirPath "Aila.exe")
    }
}

if ($Tier -in @("decode", "all")) {
    $resolvedModel = Resolve-RequiredModelDir -TierLabel "Decode"
    $results += Invoke-Step "Real-Model Decode Benchmark (256 / 512 tokens, greedy)" {
        pwsh -NoProfile -File "$RepoRoot\tools\decode-bench.ps1" -Model $resolvedModel -Exe (Join-Path $BuildDirPath "Aila.exe") -MaxTokens "256,512"
    }
}

Write-Host "`n======================================================================" -ForegroundColor Cyan
Write-Host "  Verification Summary (Tier: $Tier)" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
$results | Format-Table -AutoSize
