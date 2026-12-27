[CmdletBinding()]
param(
    [string]$Model = '',
    [string]$BuildDir = 'build-aot',
    [string]$ServerDir = 'build-server',
    [string]$ServerExe = '',
    [string]$WorkerExe = '',
    [int]$Port = 8080,
    [int]$Context = 32768,
    [int]$PrefillChunk = 8192,
    [int]$MaxNewTokens = 2048,
    [ValidateSet('auto', 'bf16', 'int8')]
    [string]$KvType = 'auto',
    [int]$VramReserveMb = 1400,
    [int]$MtpMaxContext = 32768,
    [string]$HotsetProfile = '',
    [string]$ShutdownFile = '',
    [string]$DefaultTemperature = 'auto',
    [switch]$EnableMtp,
    [switch]$Warmup,
    [switch]$DisableReuse
)
$ErrorActionPreference = 'Stop'
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))

function Resolve-RepoPath {
    param([string]$Path)
    if ([IO.Path]::IsPathRooted($Path)) { return $Path }
    return [IO.Path]::GetFullPath((Join-Path $repoRoot $Path))
}

if ([string]::IsNullOrWhiteSpace($Model)) {
    $Model = $env:AILA_QWEN4EXP_MODEL_DIR
}
if ([string]::IsNullOrWhiteSpace($Model)) {
    throw 'Model directory not specified. Pass -Model <path> or set AILA_QWEN4EXP_MODEL_DIR.'
}
$resolvedModel = Resolve-RepoPath $Model
if (-not (Test-Path -LiteralPath $resolvedModel -PathType Container)) {
    throw "Model directory not found: $resolvedModel"
}

$env:AILA_Q4E_VRAM_RESERVE_MB = [string]$VramReserveMb
if ($Warmup -and -not (Test-Path Env:AILA_INIT_WARMUP)) {
    $env:AILA_INIT_WARMUP = '1'
}
if (-not [string]::IsNullOrWhiteSpace($HotsetProfile)) {
    $resolvedProfile = Resolve-RepoPath $HotsetProfile
    if (-not (Test-Path -LiteralPath $resolvedProfile)) {
        throw "Hotset profile not found: $resolvedProfile"
    }
    $env:AILA_Q4E_HOTSET_PROFILE = $resolvedProfile
}

$resolvedDefaultTemp = if ($DefaultTemperature -ne 'auto') {
    $DefaultTemperature
} elseif ($EnableMtp) {
    '0'
} else {
    '0.6'
}

$resolvedBuildDir = Resolve-RepoPath $BuildDir
$resolvedServerDir = Resolve-RepoPath $ServerDir
$serverPath = if (-not [string]::IsNullOrWhiteSpace($ServerExe)) {
    Resolve-RepoPath $ServerExe
} else {
    Join-Path $resolvedServerDir 'AilaServer.exe'
}
$workerPath = if (-not [string]::IsNullOrWhiteSpace($WorkerExe)) {
    Resolve-RepoPath $WorkerExe
} else {
    Join-Path $resolvedBuildDir 'AilaWorker.exe'
}
if (-not (Test-Path -LiteralPath $serverPath -PathType Leaf)) {
    throw "Server executable not found: $serverPath (pass -ServerDir or -ServerExe to override)"
}
if (-not (Test-Path -LiteralPath $workerPath -PathType Leaf)) {
    throw "Worker executable not found: $workerPath (pass -BuildDir or -WorkerExe to override)"
}
$serverArgs = @(
    '--worker', $workerPath,
    '--model', $resolvedModel,
    '--backend', 'qwen4exp_nf4',
    '--kv-type', $KvType,
    '--model-id', 'qwen4exp',
    '--port', [string]$Port,
    '--context', [string]$Context,
    '--sessions', '1',
    '--decode-batch-size', '1',
    '--prefill-chunk-size', [string]$PrefillChunk,
    '--max-new-tokens', [string]$MaxNewTokens,
    '--default-temperature', $resolvedDefaultTemp,
    '--max-body-bytes', '4194304',
    '--reuse-sessions', ([string][int](-not $DisableReuse)),
    '--request-timeout-ms', '600000'
)
if ($EnableMtp) {
    $serverArgs += @('--mtp', '--mtp-max-context', [string]([Math]::Min($Context, $MtpMaxContext)))
} else {
    $serverArgs += @('--no-mtp')
}
if (-not [string]::IsNullOrWhiteSpace($ShutdownFile)) {
    $serverArgs += @('--shutdown-file', $ShutdownFile)
}
& $serverPath @serverArgs
exit $LASTEXITCODE
