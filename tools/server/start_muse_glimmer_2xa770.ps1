[CmdletBinding()]
param(
    [string]$ModelDir = '',
    [string]$DraftDir = '',
    [string]$ServerExe = '',
    [string]$WorkerExe = '',
    [string]$PpDevices = '0,1',
    [string]$PpSplit = '30,22',
    [int]$MicroChunk = 768,
    [int]$Context = 32768,
    [int]$Sessions = 4,
    [int]$DecodeBatch = 4,
    [int]$Port = 8080,
    [string]$HostAddr = '127.0.0.1',
    [switch]$KvQsa,
    [int]$KvQsaTopK = 512,
    [string]$KvQsaDir = '',
    [switch]$Vision,
    [switch]$VisionDynamic,
    [switch]$NoDFlash2
)

$ErrorActionPreference = 'Stop'

if ($Sessions -lt 1 -or $Sessions -gt 8) { throw "Sessions must be 1..8 (got $Sessions)" }
# Non-speculative continuous decode-batch wire ceiling is 4; PairPP 4+4 scales up to c=8 via -Sessions 8.
$EffBatch = [Math]::Min(4, [Math]::Min($DecodeBatch, $Sessions))
if ($EffBatch -lt 1 -or $EffBatch -gt 4) { throw "DecodeBatch must be 1..4 (got $EffBatch)" }

$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))

function Resolve-FirstExisting([string[]]$Candidates) {
    foreach ($c in $Candidates) {
        if (-not [string]::IsNullOrWhiteSpace($c) -and (Test-Path -LiteralPath $c)) {
            return $c
        }
    }
    return ''
}

if ([string]::IsNullOrWhiteSpace($ServerExe)) {
    $ServerExe = Resolve-FirstExisting @(
        (Join-Path $repoRoot 'build-server/AilaServer.exe'),
        (Join-Path $repoRoot 'AilaServer.exe')
    )
}
if ([string]::IsNullOrWhiteSpace($WorkerExe)) {
    $WorkerExe = Resolve-FirstExisting @(
        (Join-Path $repoRoot 'build-aot/AilaWorker.exe'),
        (Join-Path $repoRoot 'aila_runtime/AilaWorker.exe')
    )
}
if ([string]::IsNullOrWhiteSpace($ServerExe) -or -not (Test-Path -LiteralPath $ServerExe)) {
    throw "AilaServer.exe not found. See docs/models/MuseGlimmer_INT4Sym.md or pass -ServerExe <path>."
}
if ([string]::IsNullOrWhiteSpace($WorkerExe) -or -not (Test-Path -LiteralPath $WorkerExe)) {
    throw "AilaWorker.exe not found. See docs/models/MuseGlimmer_INT4Sym.md or pass -WorkerExe <path>."
}

if ([string]::IsNullOrWhiteSpace($ModelDir)) {
    $ModelDir = Resolve-FirstExisting @(
        $env:AILA_MODEL_DIR,
        (Join-Path $repoRoot 'models/Muse-Glimmer-1.5-30B-INT4Sym')
    )
}
if ([string]::IsNullOrWhiteSpace($ModelDir) -or -not (Test-Path -LiteralPath $ModelDir)) {
    throw "Model directory not found. Pass -ModelDir <path> or set AILA_MODEL_DIR."
}

if (-not $NoDFlash2) {
    if ([string]::IsNullOrWhiteSpace($DraftDir)) {
        $DraftDir = Resolve-FirstExisting @(
            $env:AILA_DFLASH2_MODEL,
            (Join-Path $repoRoot 'models/Muse-Glimmer-1.5-30B-assistant')
        )
    }
    if ([string]::IsNullOrWhiteSpace($DraftDir) -or -not (Test-Path -LiteralPath $DraftDir)) {
        throw "DFlash-2 drafter directory not found. Pass -DraftDir <path> or use -NoDFlash2."
    }
}

# Verified runtime env for 2x Intel Arc A770 (PP=2, INT4Sym + Aurex native W4A8)
$env:UR_LOADER_USE_LEVEL_ZERO_V2  = '0'
$env:AILA_MUSE_PARALLEL_LOAD      = '1'
$env:AILA_MUSE_LM_HEAD_INT4SYM    = '1'
$env:AILA_MUSE_SPLITK_EPILOGUE    = '1'
$env:AILA_MUSE_VERIFY_BATCH       = '1'
$env:AILA_MUSE_VERIFY_BATCH_MIN_C = '4'
$env:AILA_MUSE_VB_MAX_CHUNK       = '12'
$env:AILA_MUSE_VB_PAIR_PINGPONG   = '1'
$env:AILA_MUSE_VB_PAIR_MIN_GROUP  = '3'
$env:AILA_MUSE_PRESIZE_ROWS       = '768'
$env:AILA_PREFILL_SHORT_PRIORITY  = '1'
$env:AILA_PREFILL_PREEMPT_SLICE   = '2304'
$env:AILA_PREFILL_INTRA_YIELD     = '1'
$env:AILA_DFLASH2_ASYNC_PREQUANT  = '1'
$env:AILA_DFLASH2_PREQUANT_THREADS = '8'
$env:AILA_DFLASH2_DISK_CACHE      = '1'
$env:AILA_PP_SHARED_CTX           = '1'
$env:AILA_PP_COPY_ENGINE          = '0'
$env:AILA_MUSE_VISION             = if ($Vision -or $VisionDynamic) { '1' } else { '0' }
$env:AILA_MUSE_VISION_DYNAMIC     = if ($VisionDynamic) { '1' } else { '0' }
$env:AILA_DFLASH2_FUSED_QKV       = '1'
if ($KvQsa) {
    if ([string]::IsNullOrWhiteSpace($KvQsaDir)) {
        $KvQsaDir = Resolve-FirstExisting @(
            $env:AILA_MUSE_KVQSA_MODEL,
            (Join-Path $repoRoot 'models/Muse-Glimmer-1.5-30B-KVQSA-13Global')
        )
    }
    if ([string]::IsNullOrWhiteSpace($KvQsaDir) -or -not (Test-Path -LiteralPath $KvQsaDir)) {
        throw "KVQSA adapter directory not found. Pass -KvQsaDir <path> or set AILA_MUSE_KVQSA_MODEL."
    }
    $env:AILA_MUSE_KVQSA_MODEL           = $KvQsaDir
    $env:AILA_MUSE_KVQSA_PREFILL         = '1'
    $env:AILA_MUSE_KVQSA_PREFILL_SUBROWS = '768'
    $env:AILA_MUSE_KVQSA_TOPK            = "$KvQsaTopK"
} else {
    $env:AILA_MUSE_KVQSA_MODEL   = ''
    $env:AILA_MUSE_KVQSA_PREFILL = '0'
    $env:AILA_MUSE_KVQSA_TOPK    = ''
}
$env:AILA_DEFAULT_REASONING_EFFORT = 'low'

$argsList = @(
    '--model', $ModelDir,
    '--worker', $WorkerExe,
    '--pp-devices', $PpDevices,
    '--pp-split', $PpSplit,
    '--pp-prefill-micro-chunk', "$MicroChunk",
    '--context', "$Context",
    '--sessions', "$Sessions",
    '--decode-batch-size', "$EffBatch",
    '--host', $HostAddr,
    '--port', "$Port"
)

if (-not $NoDFlash2) {
    $env:AILA_DFLASH2_MODEL = $DraftDir
    $env:AILA_DFLASH2_QUANT = 'int4sym-all'
    $argsList += @(
        '--dflash2-model', $DraftDir,
        '--dflash2-quant', 'int4sym-all'
    )
} else {
    $env:AILA_DFLASH2_MODEL = ''
    $env:AILA_DFLASH2_QUANT = ''
}

Write-Host "Starting AilaServer on http://${HostAddr}:$Port (PP=$PpDevices split=$PpSplit ctx=$Context sessions=$Sessions batch=$EffBatch DFlash2=$(-not $NoDFlash2) Vision=$([bool]($Vision -or $VisionDynamic)) VisionDynamic=$([bool]$VisionDynamic) KvQsa=$([bool]$KvQsa))"
Write-Host "  Server : $ServerExe"
Write-Host "  Worker : $WorkerExe"
Write-Host "  Model  : $ModelDir"
if (-not $NoDFlash2) {
    Write-Host "  Draft  : $DraftDir (int4sym-all)"
}
& $ServerExe @argsList
exit $LASTEXITCODE
