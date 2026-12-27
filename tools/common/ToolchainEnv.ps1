Set-StrictMode -Version Latest

function Get-AilaToolchainRepoRoot {
    $toolsDir = Split-Path -Parent $PSScriptRoot
    $repoRoot = Split-Path -Parent $toolsDir
    return [System.IO.Path]::GetFullPath($repoRoot)
}

function Resolve-AilaPath {
    param(
        [Parameter(Mandatory = $true)]
        [string]$RepoRoot,

        [Parameter(Mandatory = $true)]
        [string]$Path
    )

    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }

    return [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $Path))
}

function Read-AilaJsonFile {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path
    )

    if (-not (Test-Path -LiteralPath $Path)) {
        throw "JSON file not found: $Path"
    }

    return Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
}

function Get-AilaWindowsPathKey {
    param([Parameter(Mandatory = $true)][string]$Path)

    $cleaned = $Path.Trim().Trim('"').Replace('/', '\')
    return [System.IO.Path]::GetFullPath($cleaned).TrimEnd('\')
}

function Get-AilaCanonicalWindowsPathKey {
    param([Parameter(Mandatory = $true)][string]$Path)

    $cleaned = $Path.Trim().Trim('"').Replace('/', '\')
    $fullPath = [System.IO.Path]::GetFullPath($cleaned)
    $pathRoot = [System.IO.Path]::GetPathRoot($fullPath)
    if ([string]::IsNullOrWhiteSpace($pathRoot)) {
        throw "Path has no filesystem root: $Path"
    }

    $current = $pathRoot
    $relative = $fullPath.Substring($pathRoot.Length)
    $segments = @($relative -split '[\\/]' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    for ($index = 0; $index -lt $segments.Count; $index++) {
        $candidate = Join-Path $current $segments[$index]
        try {
            $item = Get-Item -LiteralPath $candidate -Force -ErrorAction Stop
        }
        catch [System.Management.Automation.ItemNotFoundException] {
            for ($tailIndex = $index; $tailIndex -lt $segments.Count; $tailIndex++) {
                $current = Join-Path $current $segments[$tailIndex]
            }
            break
        }
        catch {
            throw "Failed to inspect path component '$candidate': $($_.Exception.Message)"
        }

        if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            try {
                $target = $item.ResolveLinkTarget($true)
            }
            catch {
                throw "Failed to resolve reparse point '$candidate': $($_.Exception.Message)"
            }
            if ($null -eq $target) {
                throw "Failed to resolve reparse point '$candidate'."
            }
            $current = [System.IO.Path]::GetFullPath($target.FullName)
            continue
        }

        $current = $item.FullName
    }

    return [System.IO.Path]::TrimEndingDirectorySeparator([System.IO.Path]::GetFullPath($current))
}

function Test-AilaCanonicalPathKeyWithinRootKey {
    param(
        [Parameter(Mandatory = $true)][string]$PathKey,
        [Parameter(Mandatory = $true)][string]$RootKey
    )

    $rootPrefix = if ([System.IO.Path]::EndsInDirectorySeparator($RootKey)) { $RootKey } else { $RootKey + '\' }
    return $PathKey.Equals($RootKey, [System.StringComparison]::OrdinalIgnoreCase) -or
        $PathKey.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase)
}

function Test-AilaPathWithinRoot {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Root
    )

    $pathKey = Get-AilaCanonicalWindowsPathKey -Path $Path
    $rootKey = Get-AilaCanonicalWindowsPathKey -Path $Root
    return Test-AilaCanonicalPathKeyWithinRootKey -PathKey $pathKey -RootKey $rootKey
}

function Get-AilaUniquePathSegments {
    param([Parameter(Mandatory = $true)][string[]]$Segments)

    $result = New-Object System.Collections.Generic.List[string]
    $seen = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($segment in $Segments) {
        if ([string]::IsNullOrWhiteSpace($segment)) {
            continue
        }

        $trimmed = $segment.Trim()
        if ($seen.Add((Get-AilaWindowsPathKey -Path $trimmed))) {
            $result.Add($trimmed)
        }
    }
    return $result.ToArray()
}

function Get-AilaBoundedDiagnosticText {
    param(
        [AllowNull()][string]$Text,
        [ValidateRange(64, 65536)][int]$MaxLength = 2048
    )

    if ([string]::IsNullOrWhiteSpace($Text)) {
        return '<empty>'
    }

    $trimmed = $Text.Trim()
    if ($trimmed.Length -le $MaxLength) {
        return $trimmed
    }

    $omitted = $trimmed.Length - $MaxLength
    return $trimmed.Substring(0, $MaxLength) + "... <truncated $omitted characters>"
}

# ---------------------------------------------------------------------------
# MSVC-only helpers (zero Intel oneAPI dependency)
# ---------------------------------------------------------------------------

function Resolve-AilaVisualStudioRoot {
    param(
        [string]$VsWherePath = '',
        [string[]]$FallbackRoots = @()
    )

    $candidates = New-Object System.Collections.Generic.List[string]

    $effectiveVsWhere = $VsWherePath
    if ([string]::IsNullOrWhiteSpace($effectiveVsWhere)) {
        $programFilesX86 = [System.Environment]::GetEnvironmentVariable('ProgramFiles(x86)')
        if (-not [string]::IsNullOrWhiteSpace($programFilesX86)) {
            $effectiveVsWhere = Join-Path $programFilesX86 'Microsoft Visual Studio\Installer\vswhere.exe'
        }
    }

    if (-not [string]::IsNullOrWhiteSpace($effectiveVsWhere) -and
        (Test-Path -LiteralPath $effectiveVsWhere -PathType Leaf)) {
        $installPaths = @(& $effectiveVsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null)
        foreach ($installPath in $installPaths) {
            if (-not [string]::IsNullOrWhiteSpace([string]$installPath)) {
                $candidates.Add(([string]$installPath).Trim())
            }
        }
    }

    $effectiveFallbacks = if ($FallbackRoots.Count -gt 0) {
        $FallbackRoots
    }
    else {
        @(
            'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools',
            'C:\Program Files\Microsoft Visual Studio\18\Community',
            'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools',
            'C:\Program Files\Microsoft Visual Studio\2022\Community'
        )
    }
    foreach ($fallback in $effectiveFallbacks) {
        if (-not [string]::IsNullOrWhiteSpace($fallback)) {
            $candidates.Add($fallback)
        }
    }

    foreach ($candidate in $candidates) {
        if (-not (Test-Path -LiteralPath $candidate -PathType Container)) {
            continue
        }
        $vsDevCmd = Join-Path $candidate 'Common7/Tools/VsDevCmd.bat'
        $vsVarsAll = Join-Path $candidate 'VC/Auxiliary/Build/vcvarsall.bat'
        if ((Test-Path -LiteralPath $vsDevCmd -PathType Leaf) -or
            (Test-Path -LiteralPath $vsVarsAll -PathType Leaf)) {
            return $candidate
        }
    }

    return $null
}

function Resolve-AilaVsVarsAllBat {
    param(
        [string]$VsWherePath = '',
        [string[]]$FallbackRoots = @()
    )

    $vsRoot = Resolve-AilaVisualStudioRoot -VsWherePath $VsWherePath -FallbackRoots $FallbackRoots
    if ([string]::IsNullOrWhiteSpace($vsRoot)) {
        return $null
    }

    $candidate = Join-Path $vsRoot 'VC/Auxiliary/Build/vcvarsall.bat'
    if (Test-Path -LiteralPath $candidate -PathType Leaf) {
        return $candidate
    }
    return $null
}

function Import-AilaMsvcEnvironment {
    param(
        [switch]$ClearCompilerFlags,
        [string]$Arch = 'x64',
        [string]$HostArch = 'x64',
        [string]$VsWherePath = '',
        [string[]]$FallbackRoots = @()
    )

    $vsRoot = Resolve-AilaVisualStudioRoot -VsWherePath $VsWherePath -FallbackRoots $FallbackRoots
    if ([string]::IsNullOrWhiteSpace($vsRoot)) {
        throw 'A Visual Studio C++ installation is required (not found via vswhere.exe or standard VS 18/2022 paths).'
    }

    $vsDevCmd = Join-Path $vsRoot 'Common7/Tools/VsDevCmd.bat'
    if (-not (Test-Path -LiteralPath $vsDevCmd -PathType Leaf)) {
        throw "Visual Studio VsDevCmd.bat not found under '$vsRoot'."
    }

    $comSpec = [System.Environment]::GetEnvironmentVariable('ComSpec')
    if ([string]::IsNullOrWhiteSpace($comSpec)) {
        $systemRoot = [System.Environment]::GetEnvironmentVariable('SystemRoot')
        if ([string]::IsNullOrWhiteSpace($systemRoot)) {
            throw 'Unable to locate cmd.exe (ComSpec and SystemRoot are unset).'
        }
        $comSpec = Join-Path $systemRoot 'System32\cmd.exe'
    }

    $devCommand = '""{0}" -no_logo -arch={1} -host_arch={2} && set"' -f $vsDevCmd, $Arch, $HostArch
    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $comSpec
    $startInfo.Arguments = '/d /s /c ' + $devCommand
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true

    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    try {
        if (-not $process.Start()) {
            throw "Failed to start MSVC environment process: $comSpec"
        }
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $process.WaitForExit()
        $standardOutput = $stdoutTask.GetAwaiter().GetResult()
        $standardError = $stderrTask.GetAwaiter().GetResult()
        if ($process.ExitCode -ne 0) {
            $errorContext = Get-AilaBoundedDiagnosticText -Text $standardError
            throw "Unable to import the MSVC environment (exit code $($process.ExitCode)): $errorContext"
        }
    }
    finally {
        $process.Dispose()
    }

    foreach ($line in ($standardOutput -split '\r?\n')) {
        if ($line -match '^([^=]+)=(.*)$') {
            [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
        }
    }

    $env:VSLANG = '1033'
    if ($ClearCompilerFlags) {
        foreach ($variable in @('CL', '_CL_', 'CFLAGS', 'CXXFLAGS', 'LDFLAGS')) {
            [System.Environment]::SetEnvironmentVariable($variable, [NullString]::Value, 'Process')
        }
    }

    return $vsRoot
}

# ---------------------------------------------------------------------------
# Intel oneAPI stack helpers
# ---------------------------------------------------------------------------

function Get-AilaOneApiPathListVariableNames {
    return @('PATH', 'LIB', 'INCLUDE', 'CMAKE_PREFIX_PATH', 'PKG_CONFIG_PATH', 'CPATH', 'C_INCLUDE_PATH', 'CPLUS_INCLUDE_PATH')
}

function Get-AilaOneApiRootVariableNames {
    return @('CMPLR_ROOT', 'DNNLROOT', 'TBBROOT', 'UMF_ROOT', 'ONEAPI_ROOT')
}

function Remove-AilaManagedOneApiPathSegments {
    param(
        [AllowEmptyString()][string]$Value,
        [Parameter(Mandatory = $true)][string]$OneApiRoot
    )

    if ([string]::IsNullOrWhiteSpace($Value)) {
        return ''
    }

    $familyRoots = @('compiler', 'dnnl', 'tbb', 'umf', 'tcm') | ForEach-Object { Join-Path $OneApiRoot $_ }
    $kept = New-Object System.Collections.Generic.List[string]
    foreach ($segment in ($Value -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })) {
        $isManaged = $false
        foreach ($familyRoot in $familyRoots) {
            if (Test-AilaPathWithinRoot -Path $segment -Root $familyRoot) {
                $isManaged = $true
                break
            }
        }
        if (-not $isManaged) {
            $kept.Add($segment.Trim())
        }
    }

    if ($kept.Count -eq 0) {
        return ''
    }
    return [string]::Join(';', (Get-AilaUniquePathSegments -Segments $kept.ToArray()))
}

function Get-AilaOneApiStackConfig {
    param(
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [string]$Path = 'perf/oneapi-stacks.json'
    )

    $fullPath = Resolve-AilaPath -RepoRoot $RepoRoot -Path $Path
    $config = Read-AilaJsonFile -Path $fullPath
    $schemaProperty = if ($null -eq $config) { $null } else { $config.PSObject.Properties['schemaVersion'] }
    if ($null -eq $schemaProperty) {
        throw 'Unsupported oneAPI stack config schema: <missing>'
    }

    $schemaVersion = $schemaProperty.Value
    if ($schemaVersion -ne 1) {
        throw "Unsupported oneAPI stack config schema: $schemaVersion"
    }
    return $config
}

function Get-AilaOneApiStack {
    param(
        [Parameter(Mandatory = $true)]$Config,
        [Parameter(Mandatory = $true)][string]$Name
    )

    $stacksProperty = $Config.PSObject.Properties['stacks']
    if ($null -eq $stacksProperty -or $null -eq $stacksProperty.Value) {
        throw "oneAPI stack '$Name' not found."
    }

    $stackProperty = $stacksProperty.Value.PSObject.Properties[$Name]
    if ($null -eq $stackProperty -or $null -eq $stackProperty.Value) {
        throw "oneAPI stack '$Name' not found."
    }
    $stack = $stackProperty.Value

    foreach ($property in @('compilerRoot', 'dnnlRoot', 'tbbRoot', 'umfRoot')) {
        $rootProperty = $stack.PSObject.Properties[$property]
        if ($null -eq $rootProperty) {
            throw "oneAPI stack '$Name' is missing required root property '$property'."
        }

        $path = [string]$rootProperty.Value
        if ([string]::IsNullOrWhiteSpace($path)) {
            throw "oneAPI stack '$Name' has blank $property."
        }
        if (-not (Test-Path -LiteralPath $path -PathType Container)) {
            throw "oneAPI stack '$Name' $property is not a directory: '$path'."
        }
    }

    $result = [ordered]@{ name = $Name }
    foreach ($sourceProperty in $stack.PSObject.Properties) {
        $result[$sourceProperty.Name] = $sourceProperty.Value
    }
    return [pscustomobject]$result
}

function Get-AilaOneApiStackMetadata {
    param([Parameter(Mandatory = $true)]$Stack)

    $compiler = Join-Path $Stack.compilerRoot 'bin/icx-cl.exe'
    if (-not (Test-Path -LiteralPath $compiler -PathType Leaf)) {
        throw "Compiler executable not found: $compiler"
    }

    $versionText = (& $compiler --version 2>&1 | Out-String)
    $compilerExitCode = $LASTEXITCODE
    if ($compilerExitCode -ne 0) {
        throw "Compiler version query failed for $compiler with exit code $compilerExitCode."
    }

    $compilerVersionMatch = [regex]::Match($versionText, 'Version\s+(\d+\.\d+\.\d+)')
    if (-not $compilerVersionMatch.Success) {
        throw "Unable to parse compiler version from $compiler"
    }
    $compilerVersion = $compilerVersionMatch.Groups[1].Value
    if ($compilerVersion -ne [string]$Stack.expectedCompilerVersion) {
        throw "Compiler version mismatch for oneAPI stack '$($Stack.name)': expected '$($Stack.expectedCompilerVersion)', actual '$compilerVersion'."
    }

    $dnnlVersionFile = Join-Path $Stack.dnnlRoot 'lib/cmake/dnnl/dnnl-config-version.cmake'
    if (-not (Test-Path -LiteralPath $dnnlVersionFile -PathType Leaf)) {
        throw "oneDNN version file not found: $dnnlVersionFile"
    }

    $dnnlText = Get-Content -LiteralPath $dnnlVersionFile -Raw
    $dnnlVersionMatch = [regex]::Match($dnnlText, 'set\(PACKAGE_VERSION\s+"([^"]+)"\)')
    if (-not $dnnlVersionMatch.Success) {
        throw "Unable to parse oneDNN version from $dnnlVersionFile"
    }
    $dnnlVersion = $dnnlVersionMatch.Groups[1].Value
    if ($dnnlVersion -ne [string]$Stack.expectedDnnlVersion) {
        throw "oneDNN version mismatch for oneAPI stack '$($Stack.name)': expected '$($Stack.expectedDnnlVersion)', actual '$dnnlVersion'."
    }

    return [pscustomobject]@{
        name            = $Stack.name
        role            = $Stack.role
        compilerPath    = $compiler
        compilerVersion = $compilerVersion
        dnnlRoot        = [string]$Stack.dnnlRoot
        dnnlVersion     = $dnnlVersion
        tbbRoot         = [string]$Stack.tbbRoot
        tbbVersion      = Split-Path $Stack.tbbRoot -Leaf
        umfRoot         = [string]$Stack.umfRoot
        expectedSyclDll = [string]$Stack.expectedSyclDll
    }
}

function Import-AilaBatchEnvironment {
    param([Parameter(Mandatory = $true)][string[]]$Scripts)

    $vsDevCmd = Resolve-AilaVsVarsAllBat
    if (-not $vsDevCmd -or -not (Test-Path -LiteralPath $vsDevCmd -PathType Leaf)) {
        throw 'Visual Studio vcvarsall.bat not found via vswhere.exe or standard VS 18/2022 paths.'
    }

    $calls = New-Object System.Collections.Generic.List[string]
    $calls.Add("call `"$vsDevCmd`" amd64 >nul")
    $oneApiRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $Scripts[0])))
    $calls.Add("set `"ONEAPI_ROOT=$oneApiRoot`"")
    foreach ($script in $Scripts) {
        if (-not (Test-Path -LiteralPath $script)) {
            throw "Environment script not found: $script"
        }
        $calls.Add("call `"$script`" >nul")
    }
    $calls.Add('set')

    $cmdPath = Join-Path $env:SystemRoot 'System32\cmd.exe'
    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $cmdPath
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.CreateNoWindow = $true
    foreach ($key in (Get-AilaOneApiPathListVariableNames)) {
        if ($startInfo.Environment.ContainsKey($key)) {
            $startInfo.Environment[$key] = Remove-AilaManagedOneApiPathSegments -Value $startInfo.Environment[$key] -OneApiRoot $oneApiRoot
        }
    }
    foreach ($key in (Get-AilaOneApiRootVariableNames)) {
        $startInfo.Environment.Remove($key) | Out-Null
    }
    $compoundCommand = $calls -join ' && '
    $startInfo.Arguments = '/d /s /c "' + $compoundCommand + '"'

    $result = @{}
    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    try {
        if (-not $process.Start()) {
            throw "Failed to start batch environment process: $cmdPath"
        }
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $process.WaitForExit()
        $standardOutput = $stdoutTask.GetAwaiter().GetResult()
        $standardError = $stderrTask.GetAwaiter().GetResult()
        $exitCode = $process.ExitCode
    }
    finally {
        $process.Dispose()
    }

    if ($exitCode -ne 0) {
        $scriptContext = [string]::Join(', ', @($Scripts | ForEach-Object { "'$_'" }))
        $outputContext = Get-AilaBoundedDiagnosticText -Text $standardOutput
        $errorContext = Get-AilaBoundedDiagnosticText -Text $standardError
        throw "Batch environment import failed with exit code $exitCode while running cmd.exe /d /s /c for scripts: $scriptContext. stdout: $outputContext. stderr: $errorContext"
    }

    $standardOutput -split '\r?\n' | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') {
            $result[$matches[1]] = $matches[2]
        }
    }
    foreach ($required in @('PATH', 'CMPLR_ROOT')) {
        if (-not $result.ContainsKey($required) -or [string]::IsNullOrWhiteSpace([string]$result[$required])) {
            throw "Batch environment import missing required variable: $required"
        }
    }
    return $result
}

function Get-AilaOneApiStackEnvironment {
    param([Parameter(Mandatory = $true)]$Stack)

    $scripts = @(
        (Join-Path $Stack.umfRoot 'env/vars.bat'),
        (Join-Path $Stack.tbbRoot 'env/vars.bat'),
        (Join-Path $Stack.dnnlRoot 'env/vars.bat'),
        (Join-Path $Stack.compilerRoot 'env/vars.bat')
    )
    $envMap = Import-AilaBatchEnvironment -Scripts $scripts
    $umfRoot = [System.IO.Path]::GetFullPath([string]$Stack.umfRoot)
    $umfLatest = Join-Path (Split-Path -Parent $umfRoot) 'latest'
    $umfLatestPattern = [regex]::Escape($umfLatest)
    foreach ($key in (Get-AilaOneApiPathListVariableNames)) {
        if ($envMap.ContainsKey($key)) {
            $normalizedValue = [regex]::Replace(
                [string]$envMap[$key],
                $umfLatestPattern,
                $umfRoot,
                [System.Text.RegularExpressions.RegexOptions]::IgnoreCase
            )
            $segments = @($normalizedValue -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
            $envMap[$key] = if ($segments.Count -eq 0) { '' } else { [string]::Join(';', (Get-AilaUniquePathSegments -Segments $segments)) }
        }
    }
    $envMap['UMF_ROOT'] = $umfRoot

    $compilerRoot = [System.IO.Path]::GetFullPath([string]$Stack.compilerRoot)
    $compilerFamilyRoot = Split-Path -Parent $compilerRoot
    $inheritedPath = @($envMap['PATH'] -split ';' | Where-Object {
        if ([string]::IsNullOrWhiteSpace($_)) {
            return $false
        }

        return -not (Test-AilaPathWithinRoot -Path $_ -Root $compilerFamilyRoot) -or
            (Test-AilaPathWithinRoot -Path $_ -Root $compilerRoot)
    })
    $pathSegments = @(
        (Join-Path $Stack.compilerRoot 'bin'),
        (Join-Path $Stack.dnnlRoot 'bin'),
        (Join-Path $Stack.tbbRoot 'bin'),
        (Join-Path $Stack.umfRoot 'bin')
    ) + $inheritedPath
    $envMap['PATH'] = [string]::Join(';', (Get-AilaUniquePathSegments -Segments $pathSegments))
    return $envMap
}

function Set-AilaProcessEnvironment {
    param([Parameter(Mandatory = $true)][hashtable]$Environment)

    foreach ($key in ((Get-AilaOneApiPathListVariableNames) + (Get-AilaOneApiRootVariableNames))) {
        if (-not $Environment.ContainsKey($key)) {
            [System.Environment]::SetEnvironmentVariable($key, [System.Management.Automation.Language.NullString]::Value, 'Process')
        }
    }
    foreach ($entry in $Environment.GetEnumerator()) {
        [System.Environment]::SetEnvironmentVariable($entry.Key, [string]$entry.Value, 'Process')
    }
}

function Resolve-AilaOclocBinDir {
    param([Parameter(Mandatory = $true)][string]$CompilerRoot)

    $oneApiParent = Split-Path -Parent (Split-Path -Parent $CompilerRoot)
    $compilerVerName = Split-Path -Leaf $CompilerRoot
    $oclocBinCandidates = @(
        (Join-Path $oneApiParent "ocloc/$compilerVerName/bin"),
        (Join-Path $oneApiParent "$compilerVerName/bin"),
        (Join-Path $oneApiParent 'ocloc/latest/bin')
    )
    foreach ($candidate in $oclocBinCandidates) {
        if (Test-Path -LiteralPath (Join-Path $candidate 'ocloc.exe') -PathType Leaf) {
            return $candidate
        }
    }
    return $null
}

function Import-AilaOneApiEnvironment {
    param(
        [string]$RepoRoot = '',
        [string]$StackName = 'oneapi-2026.2',
        [string]$StacksFile = 'perf/oneapi-stacks.json',
        $Stack = $null,
        [switch]$RequireOcloc
    )

    if ($null -eq $Stack) {
        if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
            $RepoRoot = Get-AilaToolchainRepoRoot
        }
        $stackConfig = Get-AilaOneApiStackConfig -RepoRoot $RepoRoot -Path $StacksFile
        $Stack = Get-AilaOneApiStack -Config $stackConfig -Name $StackName
    }

    $stackEnv = Get-AilaOneApiStackEnvironment -Stack $Stack
    Set-AilaProcessEnvironment -Environment $stackEnv

    $oclocBin = Resolve-AilaOclocBinDir -CompilerRoot ([string]$Stack.compilerRoot)
    if ($oclocBin) {
        $pathSeparator = [System.IO.Path]::PathSeparator
        $env:PATH = if ([string]::IsNullOrWhiteSpace($env:PATH)) { $oclocBin } else { "$oclocBin$pathSeparator$env:PATH" }
    }
    elseif ($RequireOcloc) {
        $oneApiParent = Split-Path -Parent (Split-Path -Parent ([string]$Stack.compilerRoot))
        throw "DG2 AOT build (-AotDg2) requested, but ocloc.exe was not found under '$oneApiParent'."
    }

    return [pscustomobject]@{
        stack       = $Stack
        environment = $stackEnv
        oclocBin    = $oclocBin
    }
}
