param(
    [string]$BuildDir = '',
    [ValidateSet('Dev', 'Dev-AOT', 'Release', 'Benchmark', 'Custom')]
    [string]$Profile = 'Custom',
    [ValidateSet('Release', 'RelWithDebInfo', 'Debug', 'MinSizeRel')]
    [string]$Config = 'Release',
    [string]$OneApiStack = 'oneapi-2026.2',
    [string]$OneApiStacksFile = 'perf\oneapi-stacks.json',
    [string[]]$Targets = @(),
    [switch]$Clean,
    [switch]$AotDg2,
    [switch]$EnableRdc,
    [ValidateSet('per_kernel', 'per_source', 'auto', 'off')]
    [string]$DeviceCodeSplit = 'per_kernel',
    [int]$ParallelLinkJobs = 16,
    [int]$Jobs = 36,
    [string]$AurexDir = ''
)

$ErrorActionPreference = 'Stop'

# Apply build profile defaults when -Profile is specified.
switch ($Profile) {
    'Dev' {
        if (-not $BuildDir) { $BuildDir = 'build-dev' }
        $AotDg2 = $false
        $EnableRdc = $false
    }
    'Dev-AOT' {
        if (-not $BuildDir) { $BuildDir = 'build-aot' }
        $AotDg2 = $true
        $EnableRdc = $false
        if (-not $PSBoundParameters.ContainsKey('DeviceCodeSplit')) {
            $DeviceCodeSplit = 'per_source'
        }
    }
    'Release' {
        if (-not $BuildDir) { $BuildDir = 'build-release' }
        $AotDg2 = $true
        $EnableRdc = $false
        if (-not $PSBoundParameters.ContainsKey('DeviceCodeSplit')) {
            $DeviceCodeSplit = 'per_kernel'
        }
    }
    'Benchmark' {
        if (-not $BuildDir) { $BuildDir = 'build-release' }
        $AotDg2 = $true
        $EnableRdc = $false
        if (-not $PSBoundParameters.ContainsKey('DeviceCodeSplit')) {
            $DeviceCodeSplit = 'per_kernel'
        }
    }
    default {
        if (-not $BuildDir) { $BuildDir = 'build' }
    }
}

. (Join-Path $PSScriptRoot 'perf\PerfCommon.ps1')

$repoRoot = Get-AilaRepoRoot
$versionFile = Join-Path $repoRoot 'VERSION.txt'
if (-not (Test-Path -LiteralPath $versionFile -PathType Leaf)) {
    throw "Missing VERSION.txt file: $versionFile"
}
$ailaVersion = ([IO.File]::ReadAllText($versionFile)).Trim()
if ($ailaVersion -notmatch '^\d+\.\d+\.\d+$') {
    throw "Invalid VERSION.txt file contents: '$ailaVersion'"
}
$buildDirPath = Resolve-AilaPath -RepoRoot $repoRoot -Path $BuildDir
$buildDirPath = Assert-AilaPathWithinRepo -RepoRoot $repoRoot -CandidatePath $buildDirPath
$gitInfo = Get-AilaGitInfo -RepoRoot $repoRoot

if ($Clean -and (Test-Path -LiteralPath $buildDirPath)) {
    if ($buildDirPath -eq $repoRoot) {
        throw 'Refusing to clean the repo root.'
    }
    Remove-Item -LiteralPath $buildDirPath -Recurse -Force
}

Ensure-AilaDirectory -Path $buildDirPath
$stackConfig = Get-AilaOneApiStackConfig -RepoRoot $repoRoot -Path $OneApiStacksFile
$stack = Get-AilaOneApiStack -Config $stackConfig -Name $OneApiStack
Assert-AilaBuildInfoMatchesOneApiStack -BuildDir $buildDirPath -Stack $stack
Assert-AilaCMakeCacheMatchesOneApiStack -BuildDir $buildDirPath -Stack $stack
$stackEnv = Get-AilaOneApiStackEnvironment -Stack $stack
Set-AilaProcessEnvironment -Environment $stackEnv
$oneApiParent = Split-Path -Parent (Split-Path -Parent $stack.compilerRoot)
$compilerVerName = Split-Path -Leaf $stack.compilerRoot
$oclocBinCandidates = @(
    (Join-Path $oneApiParent "ocloc\$compilerVerName\bin"),
    (Join-Path $oneApiParent "$compilerVerName\bin"),
    (Join-Path $oneApiParent 'ocloc\latest\bin')
)
$oclocBin = $oclocBinCandidates | Where-Object { Test-Path (Join-Path $_ 'ocloc.exe') } | Select-Object -First 1
if ($oclocBin) {
    $env:PATH = "$oclocBin;$env:PATH"
} elseif ($AotDg2) {
    throw "DG2 AOT build (-AotDg2) requested, but ocloc.exe was not found under '$oneApiParent'."
}
$stackMeta = Get-AilaOneApiStackMetadata -Stack $stack
$stackCompilerPath = Join-Path $stack.compilerRoot 'bin\icx-cl.exe'
$stackTbbCMakeDir = Join-Path $stack.tbbRoot 'lib\cmake\tbb'
$stackLegacyOption = if ($stack.allowLegacyCompiler) { 'ON' } else { 'OFF' }
$aotDg2Option = if ($AotDg2) { 'ON' } else { 'OFF' }
$noRdcOption = if ($EnableRdc) { 'OFF' } else { 'ON' }

Push-Location $repoRoot
try {
    $cmakeArgs = @(
        '-S', $repoRoot,
        '-B', $buildDirPath,
        '-G', 'Ninja',
        "-DCMAKE_BUILD_TYPE=$Config",
        "-DCMAKE_CXX_COMPILER=$stackCompilerPath",
        "-DTBB_DIR=$stackTbbCMakeDir",
        "-DAILA_ALLOW_LEGACY_ONEAPI_BASELINE=$stackLegacyOption",
        "-DAILA_SYCL_AOT_DG2=$aotDg2Option",
        "-DAILA_SYCL_NO_RDC=$noRdcOption",
        "-DAILA_SYCL_DEVICE_CODE_SPLIT=$DeviceCodeSplit",
        "-DAILA_SYCL_MAX_PARALLEL_LINK_JOBS=$ParallelLinkJobs"
    )
    if (-not [string]::IsNullOrWhiteSpace($AurexDir)) {
        $cmakeArgs += "-DAILA_AUREX_DIR=$AurexDir"
    }
    & cmake @cmakeArgs
    if ($LASTEXITCODE -ne 0) {
        throw "CMake configure failed with exit code $LASTEXITCODE."
    }

    Assert-AilaCMakeCacheMatchesOneApiStack -BuildDir $buildDirPath -Stack $stack -RequireValues
    $buildMeta = Get-AilaBuildMetadata -BuildDir $buildDirPath

    Write-Host ":: build info ::" -ForegroundColor Cyan
    Write-Host ("   repo root    : {0}" -f $repoRoot)
    Write-Host ("   git commit   : {0} ({1})" -f $gitInfo.shortCommit, $gitInfo.branch)
    Write-Host ("   build dir    : {0}" -f $buildDirPath)
    Write-Host ("   build type   : {0}" -f $buildMeta.buildType)
    Write-Host ("   oneAPI stack : {0} ({1})" -f $stackMeta.name, $stackMeta.role)
    Write-Host ("   compiler     : {0}" -f $buildMeta.compiler)
    Write-Host ("   generator    : {0}" -f $buildMeta.generator)
    Write-Host ("   profile      : {0}" -f $Profile)
    Write-Host ("   DG2 AOT      : {0} (NO_RDC={1}, split={2}, link_jobs={3})" -f $aotDg2Option, $noRdcOption, $DeviceCodeSplit, $ParallelLinkJobs)

    $buildArgs = @('--build', $buildDirPath, '--config', $Config, '--parallel', $Jobs)
    $normalizedTargets = @($Targets | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
    if ($normalizedTargets.Count -gt 0) {
        $buildArgs += '--target'
        $buildArgs += $normalizedTargets
    }
    & cmake @buildArgs
    if ($LASTEXITCODE -ne 0) {
        throw "CMake build failed with exit code $LASTEXITCODE."
    }
    Assert-AilaCMakeCacheMatchesOneApiStack -BuildDir $buildDirPath -Stack $stack -RequireValues
}
finally {
    Pop-Location
}

$buildInfoPath = Join-Path $buildDirPath 'build_info.json'
$buildId = "aila-$ailaVersion-abi1-$($gitInfo.fullCommit.ToLowerInvariant())"
Write-AilaJsonFile -Path $buildInfoPath -Data ([ordered]@{
    schemaVersion  = 2
    version        = $ailaVersion
    buildId        = $buildId
    generatedAtUtc = (Get-Date).ToUniversalTime().ToString('o')
    git            = [ordered]@{
        shortCommit = $gitInfo.shortCommit
        fullCommit  = $gitInfo.fullCommit
        branch      = $gitInfo.branch
    }
    build          = [ordered]@{
        buildDir  = $buildDirPath
        buildType = $Config
        compiler  = $buildMeta.compiler
        generator = $buildMeta.generator
    }
    oneApi          = $stackMeta
})

Write-Host (":: build metadata written to {0} ::" -f $buildInfoPath) -ForegroundColor Green
