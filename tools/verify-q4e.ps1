param(
    [ValidateSet("build", "fast", "ctest", "real", "decode", "all")]
    [string]$Tier = "ctest",
    [string[]]$Targets = @(),
    [string]$BuildDir = "build-refactor",
    [string]$Model = "D:/QwenModels/Qwen3.8-Flash-Next-BNB-NF4-v2",
    [int]$CpuJobs = 8,
    [string]$OneApiStack = "oneapi-2026.2",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
. (Join-Path $RepoRoot "tools/common/ToolchainEnv.ps1")
Set-Location $RepoRoot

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
    $buildArgs = @('--build', $BuildDir)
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
        & ".\$BuildDir\AilaBnb4BitLinearKernelTests.exe"
    }
    $results += Invoke-Step "GDN Chunk Unit & Scan Parity Tests" {
        & ".\$BuildDir\AilaGdnChunkTests.exe" --all
    }
    $results += Invoke-Step "MoE Expert XMX Pipeline Tests" {
        & ".\$BuildDir\AilaMoeExpertXmxTests.exe"
    }
    $results += Invoke-Step "HostArena & ArenaVerify & ExpertReader Tests" {
        & ".\$BuildDir\AilaQwen4ExpHostArenaTests.exe"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & ".\$BuildDir\AilaQwen4ExpArenaVerifyTests.exe"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & ".\$BuildDir\AilaQwen4ExpExpertReaderTests.exe"
    }
}

if ($Tier -in @("ctest", "all")) {
    $results += Invoke-Step "Bnb4BitLinear Kernel Tests" {
        & ".\$BuildDir\AilaBnb4BitLinearKernelTests.exe"
    }
    $results += Invoke-Step "CTest qwen4_exp Suite" {
        ctest --test-dir $BuildDir -L qwen4_exp -j $CpuJobs --output-on-failure
    }
    $results += Invoke-Step "CTest cpu|abi Fast CI Suite (-j $CpuJobs)" {
        ctest --test-dir $BuildDir -L "cpu|abi" -j $CpuJobs --output-on-failure
    }
}

if ($Tier -in @("real", "all")) {
    if (-not (Test-Path $Model)) {
        throw "Real-model tier requires model directory at '$Model'"
    }
    $results += Invoke-Step "Real-Model Module Checks (--real-model)" {
        $prevModel = $env:AILA_QWEN4EXP_MODEL_DIR
        try {
            $env:AILA_QWEN4EXP_MODEL_DIR = $Model
            & ".\$BuildDir\AilaQwen4ExpModuleTests.exe" --real-model
        } finally {
            if ($null -eq $prevModel) {
                Remove-Item Env:\AILA_QWEN4EXP_MODEL_DIR -ErrorAction SilentlyContinue
            } else {
                $env:AILA_QWEN4EXP_MODEL_DIR = $prevModel
            }
        }
    }
    $results += Invoke-Step "Real-Model Tolerance & E2E Generation (--model)" {
        & ".\$BuildDir\AilaQwen4ExpToleranceTests.exe" --model $Model
    }
    $results += Invoke-Step "Real-Model Preset & Interior Checkpoint (--preset-model)" {
        & ".\$BuildDir\AilaQwen4ExpToleranceTests.exe" --preset-model $Model
    }
    $results += Invoke-Step "Real-Model Prefill Benchmark (7764 tokens, chunk 8192)" {
        pwsh -NoProfile -File "$RepoRoot\tools\prefill-bench.ps1" -Tokens @(7878) -Chunk 8192 -Model $Model -Exe "$BuildDir\Aila.exe"
    }
}

if ($Tier -in @("decode", "all")) {
    if (-not (Test-Path $Model)) {
        throw "Decode tier requires model directory at '$Model'"
    }
    $results += Invoke-Step "Real-Model Decode Benchmark (256 / 512 tokens, greedy)" {
        pwsh -NoProfile -File "$RepoRoot\tools\decode-bench.ps1" -Model $Model -Exe "$BuildDir\Aila.exe" -MaxTokens "256,512"
    }
}

Write-Host "`n======================================================================" -ForegroundColor Cyan
Write-Host "  Verification Summary (Tier: $Tier)" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
$results | Format-Table -AutoSize
