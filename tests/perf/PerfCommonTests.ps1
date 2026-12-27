$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\..\perf\PerfCommon.ps1')

$script:TestFailures = [System.Collections.Generic.List[string]]::new()

function Assert-Equal($Expected, $Actual, [string]$Message) {
    if ($Expected -ne $Actual) {
        throw "$Message expected='$Expected' actual='$Actual'"
    }
}

function Assert-IsNull {
    param(
        [AllowNull()]$Actual,
        [Parameter(Mandatory = $true)][string]$Message
    )

    if ($null -ne $Actual) {
        throw "$Message expected a null value but received type '$($Actual.GetType().FullName)' with value '$Actual'"
    }
}

function Restore-ProcessEnvironmentVariable {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [AllowNull()]$Value
    )

    if ($null -eq $Value) {
        [System.Environment]::SetEnvironmentVariable($Name, [System.Management.Automation.Language.NullString]::Value, 'Process')
        return
    }
    [System.Environment]::SetEnvironmentVariable($Name, [string]$Value, 'Process')
}

function Get-ProcessEnvironmentSnapshot {
    $snapshot = @{}
    [System.Environment]::GetEnvironmentVariables('Process').GetEnumerator() | ForEach-Object {
        $snapshot[[string]$_.Key] = [string]$_.Value
    }
    return $snapshot
}

function Restore-ProcessEnvironmentSnapshot {
    param([Parameter(Mandatory = $true)][hashtable]$Snapshot)

    $currentKeys = @([System.Environment]::GetEnvironmentVariables('Process').Keys | ForEach-Object { [string]$_ })
    foreach ($key in $currentKeys) {
        if (-not $Snapshot.ContainsKey($key)) {
            Restore-ProcessEnvironmentVariable -Name $key -Value $null
        }
    }
    foreach ($entry in $Snapshot.GetEnumerator()) {
        Restore-ProcessEnvironmentVariable -Name $entry.Key -Value $entry.Value
    }
}

function Invoke-ChildPowerShellWithTimeout {
    param(
        [Parameter(Mandatory = $true)][string]$ScriptPath,
        [Parameter(Mandatory = $true)][string[]]$ArgumentList,
        [Parameter(Mandatory = $true)][int]$TimeoutMs
    )

    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = Join-Path $PSHOME 'pwsh.exe'
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.CreateNoWindow = $true
    foreach ($argument in @('-NoProfile', '-File', $ScriptPath) + $ArgumentList) {
        $startInfo.ArgumentList.Add($argument)
    }

    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    if (-not $process.Start()) {
        throw "Failed to start child PowerShell process: $($startInfo.FileName)"
    }
    $stdoutTask = $process.StandardOutput.ReadToEndAsync()
    $stderrTask = $process.StandardError.ReadToEndAsync()
    $completed = $process.WaitForExit($TimeoutMs)
    if (-not $completed) {
        $process.Kill($true)
        $process.WaitForExit()
    }

    return [pscustomobject]@{
        completed = $completed
        exitCode = if ($completed) { $process.ExitCode } else { $null }
        stdout = $stdoutTask.GetAwaiter().GetResult()
        stderr = $stderrTask.GetAwaiter().GetResult()
    }
}

function Assert-Throws([scriptblock]$Action, [string]$ExpectedMessageFragment, [string]$Message) {
    $caught = $null
    try {
        $null = & $Action
    }
    catch {
        $caught = $_
    }

    if ($null -eq $caught) {
        throw "$Message expected an exception containing '$ExpectedMessageFragment'"
    }

    $actual = [string]$caught.Exception.Message
    if (-not $actual.Contains($ExpectedMessageFragment)) {
        throw "$Message expected message containing='$ExpectedMessageFragment' actual='$actual'"
    }
}

function Invoke-Test([string]$Name, [scriptblock]$Test) {
    try {
        & $Test
    }
    catch {
        $script:TestFailures.Add("${Name}: $($_.Exception.Message)")
    }
}

function Get-NormalizedTestPath([string]$Path) {
    return [System.IO.Path]::GetFullPath($Path.Trim().Trim('"')).TrimEnd([char[]]@('\', '/'))
}

function Assert-PathContainsSegment([string]$PathValue, [string]$Expected, [string]$Message) {
    $expectedNormalized = Get-NormalizedTestPath -Path $Expected
    $segments = @($PathValue -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | ForEach-Object {
        Get-NormalizedTestPath -Path $_
    })
    if ($segments -notcontains $expectedNormalized) {
        throw "$Message expected PATH segment='$expectedNormalized'"
    }
}

function Assert-PathSegmentsUnique([string]$PathValue, [string]$Message) {
    $seen = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($segment in ($PathValue -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })) {
        $normalized = Get-NormalizedTestPath -Path $segment
        if (-not $seen.Add($normalized)) {
            throw "$Message duplicate PATH segment='$normalized'"
        }
    }
}

function Assert-PathContainsRoot([string]$PathValue, [string]$ExpectedRoot, [string]$Message) {
    foreach ($segment in ($PathValue -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })) {
        if (Test-AilaPathWithinRoot -Path $segment -Root $ExpectedRoot) {
            return
        }
    }
    throw "$Message expected a path under '$ExpectedRoot'"
}

function Assert-PathExcludesRoot([string]$PathValue, [string]$ExcludedRoot, [string]$Message) {
    foreach ($segment in ($PathValue -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })) {
        if (Test-AilaPathWithinRoot -Path $segment -Root $ExcludedRoot) {
            throw "$Message contains path from excluded root '$ExcludedRoot': '$segment'"
        }
    }
}

function New-TestStack([string]$Root) {
    return [pscustomobject]@{
        role                    = 'test'
        compilerRoot            = $Root
        dnnlRoot                = $Root
        tbbRoot                 = $Root
        umfRoot                 = $Root
        expectedCompilerVersion = '0.0.0'
        expectedDnnlVersion     = '0.0.0'
        expectedSyclDll         = 'sycl-test.dll'
    }
}


function New-HangingAilaExecutable {
    param([Parameter(Mandatory = $true)][string]$Directory)

    $sourcePath = Join-Path $Directory 'HangingAila.cs'
    Set-Content -LiteralPath $sourcePath -Encoding UTF8 -Value @'
using System;
using System.Diagnostics;
using System.Threading;

public static class HangingAila
{
    public static int Main(string[] args)
    {
        var child = Process.Start(new ProcessStartInfo {
            FileName = "pwsh.exe",
            Arguments = "-NoProfile -Command Start-Sleep -Seconds 120",
            UseShellExecute = false,
            CreateNoWindow = true
        });
        Console.WriteLine("CHILD_PID=" + child.Id);
        Console.Error.WriteLine("HANGING_STDERR");
        Console.Out.Flush();
        Console.Error.Flush();
        Thread.Sleep(120000);
        return 0;
    }
}
'@
    $compiler = 'C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe'
    $exePath = Join-Path $Directory 'HangingAila.exe'
    $compilerOutput = (& $compiler /nologo /target:exe "/out:$exePath" $sourcePath 2>&1 | Out-String)
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $exePath -PathType Leaf)) {
        throw "Failed to compile hanging Aila fixture: $compilerOutput"
    }
    Remove-Item -LiteralPath $sourcePath -Force
    return $exePath
}

function New-TestWavFile {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [int]$AudioFormat = 3,
        [int]$Channels = 1,
        [int]$SampleRate = 24000,
        [int]$BitsPerSample = 32,
        [int]$BlockAlign = 0,
        [int]$ByteRate = 0,
        [byte[]]$Payload = $null,
        [int]$DeclaredDataBytes = -1,
        [int]$DeclaredRiffSize = -1
    )

    if ($BlockAlign -eq 0) { $BlockAlign = $Channels * [int]($BitsPerSample / 8) }
    if ($ByteRate -eq 0) { $ByteRate = $SampleRate * $BlockAlign }
    if ($null -eq $Payload) {
        $Payload = [byte[]](0, 0, 0, 0)
    }
    if ($DeclaredDataBytes -lt 0) { $DeclaredDataBytes = $Payload.Length }
    $stream = [System.IO.File]::Create($Path)
    $writer = [System.IO.BinaryWriter]::new($stream, [System.Text.Encoding]::ASCII)
    try {
        $writer.Write([System.Text.Encoding]::ASCII.GetBytes('RIFF'))
        $actualRiffSize = [int](36 + $Payload.Length + ($Payload.Length % 2))
        $riffSizeValue = if ($DeclaredRiffSize -ge 0) { $DeclaredRiffSize } else { $actualRiffSize }
        $writer.Write([int]$riffSizeValue)
        $writer.Write([System.Text.Encoding]::ASCII.GetBytes('WAVE'))
        $writer.Write([System.Text.Encoding]::ASCII.GetBytes('fmt '))
        $writer.Write(16)
        $writer.Write([short]$AudioFormat)
        $writer.Write([short]$Channels)
        $writer.Write($SampleRate)
        $writer.Write($ByteRate)
        $writer.Write([short]$BlockAlign)
        $writer.Write([short]$BitsPerSample)
        $writer.Write([System.Text.Encoding]::ASCII.GetBytes('data'))
        $writer.Write($DeclaredDataBytes)
        $writer.Write($Payload)
        if ($Payload.Length % 2 -ne 0) { $writer.Write([byte]0) }
    }
    finally {
        $writer.Dispose()
        $stream.Dispose()
    }
}

$repoRoot = Get-AilaRepoRoot
$repoScratch = Join-Path $repoRoot "build-verifier-tests-$([guid]::NewGuid().ToString('N'))"
if (-not (Test-AilaPathWithinRoot -Path $repoScratch -Root $repoRoot)) {
    throw "Refusing to create verifier test files outside the repository: $repoScratch"
}
New-Item -ItemType Directory -Path $repoScratch -Force | Out-Null
$tempBase = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath()).TrimEnd('\') + '\'
$tempRoot = [System.IO.Path]::GetFullPath((Join-Path $tempBase "Aila-PerfCommonTests-$([guid]::NewGuid().ToString('N'))"))
if (-not $tempRoot.StartsWith($tempBase, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to create test files outside the temporary directory: $tempRoot"
}

New-Item -ItemType Directory -Path $tempRoot -Force | Out-Null
$validRoot = Join-Path $tempRoot 'root'
New-Item -ItemType Directory -Path $validRoot -Force | Out-Null
$ordinaryFile = Join-Path $tempRoot 'not-a-root.txt'
Set-Content -LiteralPath $ordinaryFile -Value 'not a directory' -Encoding UTF8
$unsupportedSchemaPath = Join-Path $tempRoot 'unsupported-schema.json'
Set-Content -LiteralPath $unsupportedSchemaPath -Value '{"schemaVersion":2,"stacks":{}}' -Encoding UTF8
$missingSchemaPath = Join-Path $tempRoot 'missing-schema.json'
Set-Content -LiteralPath $missingSchemaPath -Value '{"stacks":{}}' -Encoding UTF8
$failingBatchPath = Join-Path $tempRoot 'fail-with-37.bat'
Set-Content -LiteralPath $failingBatchPath -Value "@echo off`r`nexit /b 37" -Encoding ASCII
$diagnosticBatchPath = Join-Path $tempRoot 'fail-with-diagnostic.bat'
Set-Content -LiteralPath $diagnosticBatchPath -Value @(
    '@echo off'
    'echo diagnostic-from-stdout'
    '>&2 echo diagnostic-from-batch'
    'exit /b 23'
) -Encoding ASCII
$saturationBatchPath = Join-Path $tempRoot 'saturate-batch-pipes.bat'
Set-Content -LiteralPath $saturationBatchPath -Value @(
    '@echo off'
    'for /L %%i in (1,1,8000) do ('
    '  echo saturation-stdout-%%i-abcdefghijklmnopqrstuvwxyz-0123456789'
    '  >&2 echo saturation-stderr-%%i-abcdefghijklmnopqrstuvwxyz-0123456789'
    ')'
    'set CMPLR_ROOT=C:\saturation-compiler'
    'exit /b 0'
) -Encoding ASCII
$saturationChildPath = Join-Path $tempRoot 'invoke-saturation-import.ps1'
Set-Content -LiteralPath $saturationChildPath -Value @'
param(
    [Parameter(Mandatory = $true)][string]$PerfCommonPath,
    [Parameter(Mandatory = $true)][string]$BatchPath
)
$ErrorActionPreference = 'Stop'
. $PerfCommonPath
$environment = Import-AilaBatchEnvironment -Scripts @($BatchPath)
if ([string]::IsNullOrWhiteSpace([string]$environment.PATH) -or
    [string]::IsNullOrWhiteSpace([string]$environment.CMPLR_ROOT)) {
    throw 'Saturation import did not return required PATH and CMPLR_ROOT values.'
}
Write-Output 'SATURATION_IMPORT_PASS'
'@ -Encoding UTF8
$partialBatchPath = Join-Path $tempRoot 'missing-compiler-root.bat'
Set-Content -LiteralPath $partialBatchPath -Value "@echo off`r`nset CMPLR_ROOT=`r`nexit /b 0" -Encoding ASCII
$missingPathBatchPath = Join-Path $tempRoot 'missing-path.bat'
Set-Content -LiteralPath $missingPathBatchPath -Value "@echo off`r`nset PATH=`r`nset CMPLR_ROOT=C:\compiler`r`nexit /b 0" -Encoding ASCII
$invalidDnnlRoot = Join-Path $tempRoot 'invalid-dnnl'
$invalidDnnlVersionDir = Join-Path $invalidDnnlRoot 'lib\cmake\dnnl'
New-Item -ItemType Directory -Path $invalidDnnlVersionDir -Force | Out-Null
$invalidDnnlVersionPath = Join-Path $invalidDnnlVersionDir 'dnnl-config-version.cmake'
Set-Content -LiteralPath $invalidDnnlVersionPath -Value 'set(PACKAGE_VERSION_BROKEN "0.0.0")' -Encoding UTF8
$failingCompilerRoot = Join-Path $tempRoot 'failing-compiler'
$failingCompilerBin = Join-Path $failingCompilerRoot 'bin'
New-Item -ItemType Directory -Path $failingCompilerBin -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $env:SystemRoot 'System32\where.exe') -Destination (Join-Path $failingCompilerBin 'icx-cl.exe')

try {
    Invoke-Test 'compares median throughput samples using normalized delta' {
        $summary = Get-AilaMetricComparison -Baseline @(100, 101, 99, 100, 100) -Candidate @(96, 95, 97, 96, 96) -HigherIsBetter
        Assert-Equal 100.0 $summary.baselineMedian 'baseline median'
        Assert-Equal 96.0 $summary.candidateMedian 'candidate median'
        Assert-Equal ([double]-4.0) $summary.deltaPercent 'throughput delta'
    }

    Invoke-Test 'normalizes Aila text across punctuation case and whitespace' {
        Assert-Equal 'hello world 中文 测试' (Normalize-AilaText -Text "  HELLO,`tWorld!  中文—测试。 ") 'normalized text'
        Assert-Equal '' (Normalize-AilaText -Text '') 'empty normalized text'
    }

    Invoke-Test 'parses typed ASR transcript and metrics' {
        $asr = Parse-AilaAsrOutput -OutputText "这是一个测试`n[Language] Chinese`n[Audio: 1.0s, Latency: 500ms, Speed: 2.0x, 8 tok/s]"
        Assert-Equal '这是一个测试' $asr.text 'ASR text'
        Assert-Equal 500.0 $asr.latencyMs 'ASR latency'
        Assert-Equal 'Chinese' $asr.language 'ASR language'
        Assert-Equal 1.0 $asr.audioSeconds 'ASR audio duration'
        Assert-Equal 2.0 $asr.speed 'ASR speed'
        Assert-Equal 8.0 $asr.tokensPerSecond 'ASR token rate'
    }

    Invoke-Test 'preserves multiline ASR transcript while excluding bracketed diagnostics' {
        $asr = Parse-AilaAsrOutput -OutputText "First line.`n第二行！`n[Language] Chinese`n[Audio: 2.5s, Latency: 1250.25ms, Speed: 2.0x, 12.5 tok/s]"
        Assert-Equal "First line.`n第二行！" $asr.text 'multiline ASR text'
        Assert-Equal 1250.25 $asr.latencyMs 'fractional ASR latency'
    }

    Invoke-Test 'rejects ASR output with a missing metric line clearly' {
        Assert-Throws {
            Parse-AilaAsrOutput -OutputText "transcript`n[Language] English"
        } 'Failed to parse ASR metrics' 'missing ASR metrics'
    }

    Invoke-Test 'rejects ASR output with invalid metric values clearly' {
        Assert-Throws {
            Parse-AilaAsrOutput -OutputText "transcript`n[Language] English`n[Audio: 1.0s, Latency: nope, Speed: 2.0x, 8 tok/s]"
        } 'Failed to parse ASR metrics' 'invalid ASR metrics'
    }

    Invoke-Test 'parses typed alignment rows including escaped and Unicode text' {
        $aligned = Parse-AilaAlignmentOutput -OutputText '  "这"  0ms - 80ms'
        Assert-Equal 1 $aligned.Count 'alignment count'
        Assert-Equal 80 $aligned[0].endMs 'alignment end'

        $rows = Parse-AilaAlignmentOutput -OutputText @'
  "a \"quoted\" 字"  80ms - 160ms
"第二行" 160ms - 320ms
'@
        Assert-Equal 2 $rows.Count 'multiple alignment count'
        Assert-Equal 'a \"quoted\" 字' $rows[0].text 'escaped alignment text'
        Assert-Equal 80 $rows[0].startMs 'first alignment start'
        Assert-Equal 320 $rows[1].endMs 'second alignment end'
        Assert-Equal 'System.Int32' $rows[0].startMs.GetType().FullName 'alignment start type'
    }

    Invoke-Test 'returns an empty array when alignment output has no matching rows' {
        $aligned = @(Parse-AilaAlignmentOutput -OutputText "no timestamps here`n[diagnostic]")
        Assert-Equal 0 $aligned.Count 'empty alignment count'
    }

    Invoke-Test 'Invoke-AilaProcess times out and kills the entire process tree while draining both streams' {
        $hangingDir = Join-Path $repoScratch 'hanging-process'
        New-Item -ItemType Directory -Path $hangingDir -Force | Out-Null
        $hangingExe = New-HangingAilaExecutable -Directory $hangingDir
        $run = Invoke-AilaProcess -Executable $hangingExe -ArgumentList @('--noop') -WorkingDirectory $hangingDir -TimeoutSeconds 1
        Assert-Equal $true $run.timedOut 'process timeout flag'
        Assert-Equal $true ([string]$run.stdoutText -match 'CHILD_PID=\d+') 'timeout stdout drain'
        Assert-Equal $true ([string]$run.stderrText.Contains('HANGING_STDERR')) 'timeout stderr drain'
        $childPid = [int]([regex]::Match([string]$run.stdoutText, 'CHILD_PID=(\d+)').Groups[1].Value)
        Start-Sleep -Milliseconds 500
        Assert-Equal $false ($null -ne (Get-Process -Id $childPid -ErrorAction SilentlyContinue)) 'timeout child process terminated'
    }

    Invoke-Test 'strict WAV validation rejects malformed structure and non-finite float samples' {
        $wavScript = Join-Path $repoScratch 'inspect-wav.ps1'
        Set-Content -LiteralPath $wavScript -Encoding UTF8 -Value @'
param([Parameter(Mandatory=$true)][string]$PerfCommonPath,[Parameter(Mandatory=$true)][string]$WavPath)
$ErrorActionPreference = 'Stop'
. $PerfCommonPath
$metadata = Get-AilaWavMetadata -Path $WavPath
$metadata | ConvertTo-Json -Depth 8
'@
        $validPath = Join-Path $repoScratch 'valid-float.wav'
        New-TestWavFile -Path $validPath -Payload ([System.BitConverter]::GetBytes([single]0.25))
        $valid = Invoke-ChildPowerShellWithTimeout -ScriptPath $wavScript -ArgumentList @('-PerfCommonPath', (Join-Path $repoRoot 'perf\PerfCommon.ps1'), '-WavPath', $validPath) -TimeoutMs 30000
        Assert-Equal 0 $valid.exitCode "valid WAV exit stderr='$($valid.stderr)'"
        $validMetadata = $valid.stdout | ConvertFrom-Json
        Assert-Equal 3 $validMetadata.audioFormat 'valid WAV format'
        Assert-Equal 1 $validMetadata.frameCount 'valid WAV frame count'
        Assert-Equal 32 $validMetadata.bitsPerSample 'valid WAV bits'

        $adversarial = @(
            [pscustomobject]@{ name = 'nan'; payload = [System.BitConverter]::GetBytes([single]::NaN); expected = 'non-finite' },
            [pscustomobject]@{ name = 'infinity'; payload = [System.BitConverter]::GetBytes([single]::PositiveInfinity); expected = 'non-finite' },
            [pscustomobject]@{ name = 'block-align'; blockAlign = 2; expected = 'blockAlign' },
            [pscustomobject]@{ name = 'byte-rate'; byteRate = 1; expected = 'byteRate' },
            [pscustomobject]@{ name = 'misaligned'; payload = [byte[]](1, 2, 3); expected = 'data' },
            [pscustomobject]@{ name = 'truncated'; declaredDataBytes = 8; expected = 'chunk' },
            [pscustomobject]@{ name = 'riff-bounds'; declaredRiffSize = 12; expected = 'riff' },
            [pscustomobject]@{ name = 'unsupported'; audioFormat = 6; expected = 'format' }
        )
        foreach ($variant in $adversarial) {
            $path = Join-Path $repoScratch ("{0}.wav" -f $variant.name)
            $params = @{ Path = $path }
            foreach ($propertyName in @('payload', 'blockAlign', 'byteRate', 'declaredDataBytes', 'declaredRiffSize', 'audioFormat')) {
                $property = $variant.PSObject.Properties[$propertyName]
                if ($null -ne $property) { $params[$propertyName] = $property.Value }
            }
            New-TestWavFile @params
            $invalid = Invoke-ChildPowerShellWithTimeout -ScriptPath $wavScript -ArgumentList @('-PerfCommonPath', (Join-Path $repoRoot 'perf\PerfCommon.ps1'), '-WavPath', $path) -TimeoutMs 30000
            Assert-Equal $true $invalid.completed "invalid WAV $($variant.name) completion"
            if ($invalid.exitCode -eq 0) { throw "Invalid WAV '$($variant.name)' unexpectedly passed." }
            Assert-Equal $true (($invalid.stderr + $invalid.stdout).ToLowerInvariant().Contains($variant.expected.ToLowerInvariant())) "invalid WAV $($variant.name) diagnostic"
        }
    }

    Invoke-Test 'loads the complete real stack contract' {
        $config = Get-AilaOneApiStackConfig -RepoRoot $repoRoot
        $candidate = Get-AilaOneApiStack -Config $config -Name 'oneapi-2026.1'
        $latest = Get-AilaOneApiStack -Config $config -Name 'oneapi-2026.2'

        Assert-Equal 'candidate' $candidate.role 'candidate role'
        Assert-Equal 'C:/Program Files (x86)/Intel/oneAPI/compiler/2026.1' $candidate.compilerRoot 'candidate compiler root'
        Assert-Equal 'C:/Program Files (x86)/Intel/oneAPI/dnnl/2026.0' $candidate.dnnlRoot 'candidate oneDNN root'
        Assert-Equal 'C:/Program Files (x86)/Intel/oneAPI/tbb/2023.1' $candidate.tbbRoot 'candidate TBB root'
        Assert-Equal 'C:/Program Files (x86)/Intel/oneAPI/umf/1.1' $candidate.umfRoot 'candidate UMF root'
        Assert-Equal '2026.1.0' $candidate.expectedCompilerVersion 'candidate compiler version'
        Assert-Equal '3.11.2' $candidate.expectedDnnlVersion 'candidate oneDNN'
        Assert-Equal 'sycl9.dll' $candidate.expectedSyclDll 'candidate SYCL ABI'

        Assert-Equal 'candidate' $latest.role '2026.2 role'
        Assert-Equal 'C:/Program Files (x86)/Intel/oneAPI/compiler/2026.2' $latest.compilerRoot '2026.2 compiler root'
        Assert-Equal 'C:/Program Files (x86)/Intel/oneAPI/dnnl/2026.1' $latest.dnnlRoot '2026.2 oneDNN root'
        Assert-Equal 'C:/Program Files (x86)/Intel/oneAPI/tbb/2023.2' $latest.tbbRoot '2026.2 TBB root'
        Assert-Equal 'C:/Program Files (x86)/Intel/oneAPI/umf/1.2' $latest.umfRoot '2026.2 UMF root'
        Assert-Equal '2026.2.0' $latest.expectedCompilerVersion '2026.2 compiler version'
        Assert-Equal '3.13.2' $latest.expectedDnnlVersion '2026.2 oneDNN'
        Assert-Equal 'sycl9.dll' $latest.expectedSyclDll '2026.2 SYCL ABI'

        $candidateMeta = Get-AilaOneApiStackMetadata -Stack $candidate
        Assert-Equal 'oneapi-2026.1' $candidateMeta.name 'candidate metadata name'
        Assert-Equal 'candidate' $candidateMeta.role 'candidate metadata role'
        Assert-Equal (Join-Path $candidate.compilerRoot 'bin/icx-cl.exe') $candidateMeta.compilerPath 'candidate compiler path'
        Assert-Equal '2026.1.0' $candidateMeta.compilerVersion 'compiler version'
        Assert-Equal $candidate.dnnlRoot $candidateMeta.dnnlRoot 'candidate oneDNN root'
        Assert-Equal '3.11.2' $candidateMeta.dnnlVersion 'oneDNN version'
        Assert-Equal $candidate.tbbRoot $candidateMeta.tbbRoot 'candidate TBB root'
        Assert-Equal '2023.1' $candidateMeta.tbbVersion 'TBB version'
        Assert-Equal $candidate.umfRoot $candidateMeta.umfRoot 'candidate UMF root'
        Assert-Equal 'sycl9.dll' $candidateMeta.expectedSyclDll 'SYCL DLL'
    }

    Invoke-Test 'rejects a missing compiler metadata executable' {
        $stack = New-TestStack -Root $validRoot
        Assert-Throws {
            Get-AilaOneApiStackMetadata -Stack $stack
        } 'Compiler executable not found:' 'missing compiler executable'
    }

    Invoke-Test 'rejects a failed compiler metadata query' {
        $stack = New-TestStack -Root $validRoot
        $stack.compilerRoot = $failingCompilerRoot
        Assert-Throws {
            Get-AilaOneApiStackMetadata -Stack $stack
        } 'Compiler version query failed' 'failed compiler query'
    }

    Invoke-Test 'rejects a missing oneDNN metadata version file' {
        $config = Get-AilaOneApiStackConfig -RepoRoot $repoRoot
        $candidate = Get-AilaOneApiStack -Config $config -Name 'oneapi-2026.1'
        $candidate.dnnlRoot = $validRoot
        Assert-Throws {
            Get-AilaOneApiStackMetadata -Stack $candidate
        } 'oneDNN version file not found:' 'missing oneDNN version file'
    }

    Invoke-Test 'rejects an invalid oneDNN metadata version file' {
        $config = Get-AilaOneApiStackConfig -RepoRoot $repoRoot
        $candidate = Get-AilaOneApiStack -Config $config -Name 'oneapi-2026.1'
        $candidate.dnnlRoot = $invalidDnnlRoot
        Assert-Throws {
            Get-AilaOneApiStackMetadata -Stack $candidate
        } 'Unable to parse oneDNN version from' 'invalid oneDNN version file'
    }

    Invoke-Test 'rejects an installed compiler version that does not match the stack' {
        $config = Get-AilaOneApiStackConfig -RepoRoot $repoRoot
        $candidate = Get-AilaOneApiStack -Config $config -Name 'oneapi-2026.1'
        $candidate.expectedCompilerVersion = '0.0.0'
        Assert-Throws {
            Get-AilaOneApiStackMetadata -Stack $candidate
        } "Compiler version mismatch for oneAPI stack 'oneapi-2026.1'" 'compiler version mismatch'
    }

    Invoke-Test 'rejects an installed oneDNN version that does not match the stack' {
        $config = Get-AilaOneApiStackConfig -RepoRoot $repoRoot
        $candidate = Get-AilaOneApiStack -Config $config -Name 'oneapi-2026.1'
        $candidate.expectedDnnlVersion = '0.0.0'
        Assert-Throws {
            Get-AilaOneApiStackMetadata -Stack $candidate
        } "oneDNN version mismatch for oneAPI stack 'oneapi-2026.1'" 'oneDNN version mismatch'
    }

    Invoke-Test 'rejects an unknown dotted stack name explicitly' {
        $config = [pscustomobject]@{
            stacks = [pscustomobject]@{ 'synthetic.1' = (New-TestStack -Root $validRoot) }
        }
        Assert-Throws {
            Get-AilaOneApiStack -Config $config -Name 'missing.9'
        } "oneAPI stack 'missing.9' not found." 'unknown stack'
    }

    Invoke-Test 'rejects a missing stacks collection explicitly' {
        Assert-Throws {
            Get-AilaOneApiStack -Config ([pscustomobject]@{}) -Name 'missing.9'
        } "oneAPI stack 'missing.9' not found." 'missing stacks collection'
    }

    Invoke-Test 'rejects an unsupported schema explicitly' {
        Assert-Throws {
            Get-AilaOneApiStackConfig -RepoRoot $repoRoot -Path $unsupportedSchemaPath
        } 'Unsupported oneAPI stack config schema: 2' 'unsupported schema'
    }

    Invoke-Test 'rejects a missing schema explicitly' {
        Assert-Throws {
            Get-AilaOneApiStackConfig -RepoRoot $repoRoot -Path $missingSchemaPath
        } 'Unsupported oneAPI stack config schema: <missing>' 'missing schema'
    }

    Invoke-Test 'rejects a missing required root property explicitly' {
        $stack = [pscustomobject]@{
            dnnlRoot = $validRoot
            tbbRoot  = $validRoot
            umfRoot  = $validRoot
        }
        $config = [pscustomobject]@{ stacks = [pscustomobject]@{ 'synthetic.1' = $stack } }
        Assert-Throws {
            Get-AilaOneApiStack -Config $config -Name 'synthetic.1'
        } "missing required root property 'compilerRoot'" 'missing root property'
    }

    Invoke-Test 'rejects a blank required root explicitly' {
        $stack = New-TestStack -Root $validRoot
        $stack.compilerRoot = '   '
        $config = [pscustomobject]@{ stacks = [pscustomobject]@{ 'synthetic.1' = $stack } }
        Assert-Throws {
            Get-AilaOneApiStack -Config $config -Name 'synthetic.1'
        } 'has blank compilerRoot' 'blank root'
    }

    Invoke-Test 'rejects an ordinary file as a root' {
        $stack = New-TestStack -Root $validRoot
        $stack.compilerRoot = $ordinaryFile
        $config = [pscustomobject]@{ stacks = [pscustomobject]@{ 'synthetic.1' = $stack } }
        Assert-Throws {
            Get-AilaOneApiStack -Config $config -Name 'synthetic.1'
        } 'compilerRoot is not a directory' 'file root'
    }

    Invoke-Test 'does not mutate the source stack object' {
        $sourceStack = New-TestStack -Root $validRoot
        $config = [pscustomobject]@{ stacks = [pscustomobject]@{ 'synthetic.1' = $sourceStack } }
        $result = Get-AilaOneApiStack -Config $config -Name 'synthetic.1'

        Assert-Equal 'synthetic.1' $result.name 'returned stack name'
        if ($null -ne $sourceStack.PSObject.Properties['name']) {
            throw 'source stack unexpectedly contains an injected name property'
        }
    }

    Invoke-Test 'rejects build metadata from a different oneAPI stack' {
        $buildDir = Join-Path $tempRoot 'build-info-mismatch'
        New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
        Write-AilaJsonFile -Path (Join-Path $buildDir 'build_info.json') -Data ([ordered]@{
            schemaVersion = 2
            oneApi = [ordered]@{ name = 'oneapi-2026.2' }
        })
        $stack = [pscustomobject]@{ name = 'oneapi-2026.1' }

        Assert-Throws {
            Assert-AilaBuildInfoMatchesOneApiStack -BuildDir $buildDir -Stack $stack
        } "contains oneAPI stack 'oneapi-2026.2'" 'build info stack mismatch'
    }

    Invoke-Test 'accepts build metadata for the selected oneAPI stack' {
        $buildDir = Join-Path $tempRoot 'build-info-match'
        New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
        Write-AilaJsonFile -Path (Join-Path $buildDir 'build_info.json') -Data ([ordered]@{
            schemaVersion = 2
            oneApi = [ordered]@{ name = 'oneapi-2026.1' }
        })
        $stack = [pscustomobject]@{ name = 'oneapi-2026.1' }

        Assert-AilaBuildInfoMatchesOneApiStack -BuildDir $buildDir -Stack $stack
    }

    Invoke-Test 'rejects a cached compiler outside the selected stack' {
        $buildDir = Join-Path $tempRoot 'compiler-cache-mismatch'
        New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
        $selectedRoot = Join-Path $tempRoot 'selected'
        $otherRoot = Join-Path $tempRoot 'other'
        $stack = [pscustomobject]@{
            name = 'selected'
            compilerRoot = Join-Path $selectedRoot 'compiler\1'
            dnnlRoot = Join-Path $selectedRoot 'dnnl\1'
            tbbRoot = Join-Path $selectedRoot 'tbb\1'
        }
        Set-Content -LiteralPath (Join-Path $buildDir 'CMakeCache.txt') -Encoding UTF8 -Value @(
            "CMAKE_CXX_COMPILER:FILEPATH=$(Join-Path $otherRoot 'compiler\2\bin\icx-cl.exe')"
            "dnnl_DIR:PATH=$(Join-Path $stack.dnnlRoot 'lib\cmake\dnnl')"
            "TBB_DIR:PATH=$(Join-Path $stack.tbbRoot 'lib\cmake\tbb')"
        )

        Assert-Throws {
            Assert-AilaCMakeCacheMatchesOneApiStack -BuildDir $buildDir -Stack $stack
        } 'CMAKE_CXX_COMPILER' 'cached compiler mismatch'
    }

    Invoke-Test 'rejects a cached oneDNN directory outside the selected stack' {
        $buildDir = Join-Path $tempRoot 'dnnl-cache-mismatch'
        New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
        $selectedRoot = Join-Path $tempRoot 'selected-dnnl'
        $otherRoot = Join-Path $tempRoot 'other-dnnl'
        $stack = [pscustomobject]@{
            name = 'selected'
            compilerRoot = Join-Path $selectedRoot 'compiler\1'
            dnnlRoot = Join-Path $selectedRoot 'dnnl\1'
            tbbRoot = Join-Path $selectedRoot 'tbb\1'
        }
        Set-Content -LiteralPath (Join-Path $buildDir 'CMakeCache.txt') -Encoding UTF8 -Value @(
            "CMAKE_CXX_COMPILER:FILEPATH=$(Join-Path $stack.compilerRoot 'bin\icx-cl.exe')"
            "dnnl_DIR:PATH=$(Join-Path $otherRoot 'dnnl\2\lib\cmake\dnnl')"
            "TBB_DIR:PATH=$(Join-Path $stack.tbbRoot 'lib\cmake\tbb')"
        )

        Assert-Throws {
            Assert-AilaCMakeCacheMatchesOneApiStack -BuildDir $buildDir -Stack $stack
        } 'dnnl_DIR' 'cached oneDNN mismatch'
    }

    Invoke-Test 'rejects a cached TBB directory outside the selected stack' {
        $buildDir = Join-Path $tempRoot 'tbb-cache-mismatch'
        New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
        $selectedRoot = Join-Path $tempRoot 'selected-tbb'
        $otherRoot = Join-Path $tempRoot 'other-tbb'
        $stack = [pscustomobject]@{
            name = 'selected'
            compilerRoot = Join-Path $selectedRoot 'compiler\1'
            dnnlRoot = Join-Path $selectedRoot 'dnnl\1'
            tbbRoot = Join-Path $selectedRoot 'tbb\1'
        }
        Set-Content -LiteralPath (Join-Path $buildDir 'CMakeCache.txt') -Encoding UTF8 -Value @(
            "CMAKE_CXX_COMPILER:FILEPATH=$(Join-Path $stack.compilerRoot 'bin\icx-cl.exe')"
            "dnnl_DIR:PATH=$(Join-Path $stack.dnnlRoot 'lib\cmake\dnnl')"
            "TBB_DIR:PATH=$(Join-Path $otherRoot 'tbb\2\lib\cmake\tbb')"
        )

        Assert-Throws {
            Assert-AilaCMakeCacheMatchesOneApiStack -BuildDir $buildDir -Stack $stack
        } 'TBB_DIR' 'cached TBB mismatch'
    }

    Invoke-Test 'requires all selected stack cache values after configure' {
        $buildDir = Join-Path $tempRoot 'cache-missing-tbb'
        New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
        $selectedRoot = Join-Path $tempRoot 'selected-required'
        $stack = [pscustomobject]@{
            name = 'selected'
            compilerRoot = Join-Path $selectedRoot 'compiler\1'
            dnnlRoot = Join-Path $selectedRoot 'dnnl\1'
            tbbRoot = Join-Path $selectedRoot 'tbb\1'
        }
        Set-Content -LiteralPath (Join-Path $buildDir 'CMakeCache.txt') -Encoding UTF8 -Value @(
            "CMAKE_CXX_COMPILER:FILEPATH=$(Join-Path $stack.compilerRoot 'bin\icx-cl.exe')"
            "dnnl_DIR:PATH=$(Join-Path $stack.dnnlRoot 'lib\cmake\dnnl')"
        )

        Assert-Throws {
            Assert-AilaCMakeCacheMatchesOneApiStack -BuildDir $buildDir -Stack $stack -RequireValues
        } 'missing TBB_DIR' 'missing configured TBB value'
    }

    Invoke-Test 'imports an isolated candidate oneAPI environment' {
        $config = Get-AilaOneApiStackConfig -RepoRoot $repoRoot
        $candidate = Get-AilaOneApiStack -Config $config -Name 'oneapi-2026.1'
        $envMap = Get-AilaOneApiStackEnvironment -Stack $candidate

        Assert-Equal '2026.1' (Split-Path $envMap.CMPLR_ROOT -Leaf) 'candidate compiler root'
        if ($envMap.PATH -notmatch [regex]::Escape('compiler\2026.1\bin')) {
            throw 'candidate PATH does not contain compiler 2026.1 bin'
        }
        if ($envMap.PATH -match 'compiler\\2026\.2') {
            throw 'candidate PATH contains non-selected compiler'
        }
        if ($envMap.PATH.Contains('System.Object[]')) {
            throw 'candidate PATH contains a stringified nested array'
        }
        Assert-PathContainsSegment $envMap.PATH (Join-Path $env:SystemRoot 'System32') 'candidate inherited system path'
        Assert-PathContainsSegment $envMap.PATH (Join-Path $candidate.compilerRoot 'lib\ocloc') 'candidate selected compiler ocloc path'
        Assert-PathSegmentsUnique $envMap.PATH 'candidate PATH'
        Assert-Equal (Get-NormalizedTestPath $candidate.umfRoot) (Get-NormalizedTestPath $envMap.UMF_ROOT) 'candidate UMF root'
        foreach ($key in @('PATH', 'LIB', 'INCLUDE', 'CPATH', 'C_INCLUDE_PATH', 'CPLUS_INCLUDE_PATH')) {
            if ($envMap.ContainsKey($key) -and $envMap[$key] -match '(?i)umf[\\/]latest') {
                throw "candidate $key retains an unresolved UMF latest path"
            }
        }
    }

    Invoke-Test 'propagates a failing batch script exit code' {
        Assert-Throws {
            Import-AilaBatchEnvironment -Scripts @($failingBatchPath)
        } 'exit code 37' 'failing batch script'
    }

    Invoke-Test 'reports stderr and script context for a failing batch import' {
        $caught = $null
        try {
            Import-AilaBatchEnvironment -Scripts @($diagnosticBatchPath)
        }
        catch {
            $caught = $_
        }

        if ($null -eq $caught) {
            throw 'diagnostic batch expected an exception'
        }
        $message = [string]$caught.Exception.Message
        foreach ($fragment in @('exit code 23', 'stdout: <empty>', 'stderr: diagnostic-from-batch', 'fail-with-diagnostic.bat')) {
            if (-not $message.Contains($fragment)) {
                throw "diagnostic batch expected message containing='$fragment' actual='$message'"
            }
        }
        if ($message.Length -gt 7000) {
            throw "diagnostic batch error was not bounded: length=$($message.Length)"
        }
    }

    Invoke-Test 'bounds native diagnostic text before adding it to errors' {
        $bounded = Get-AilaBoundedDiagnosticText -Text ('x' * 5000) -MaxLength 256
        if ($bounded.Length -gt 400) {
            throw "bounded diagnostic remained too large: length=$($bounded.Length)"
        }
        if (-not $bounded.Contains('<truncated')) {
            throw "bounded diagnostic did not report truncation: '$bounded'"
        }
        if ($bounded.Contains('x' * 1000)) {
            throw 'bounded diagnostic retained an unbounded payload.'
        }
    }

    Invoke-Test 'drains saturated batch stdout and stderr pipes without deadlock' {
        $child = Invoke-ChildPowerShellWithTimeout `
            -ScriptPath $saturationChildPath `
            -ArgumentList @('-PerfCommonPath', (Join-Path $repoRoot 'perf\PerfCommon.ps1'), '-BatchPath', $saturationBatchPath) `
            -TimeoutMs 15000

        if (-not $child.completed) {
            throw 'Saturation import child timed out after 15000 ms; batch output pipes were not drained concurrently.'
        }
        if ($child.exitCode -ne 0) {
            throw "Saturation import child failed with exit code $($child.exitCode). stdout='$($child.stdout)' stderr='$($child.stderr)'"
        }
        if (-not $child.stdout.Contains('SATURATION_IMPORT_PASS')) {
            throw "Saturation import child did not report success. stdout='$($child.stdout)' stderr='$($child.stderr)'"
        }
    }

    Invoke-Test 'rejects a partial batch environment' {
        Assert-Throws {
            Import-AilaBatchEnvironment -Scripts @($partialBatchPath)
        } 'missing required variable: CMPLR_ROOT' 'partial batch environment'
    }

    Invoke-Test 'rejects a batch environment without PATH' {
        Assert-Throws {
            Import-AilaBatchEnvironment -Scripts @($missingPathBatchPath)
        } 'missing required variable: PATH' 'missing PATH batch environment'
    }

    Invoke-Test 'recognizes selected compiler paths in a custom installation root' {
        $selectedRoot = 'D:\oneAPI\compiler\2026.1'
        Assert-Equal $true (Test-AilaPathWithinRoot -Path 'D:\oneAPI\compiler\2026.1\lib\ocloc' -Root $selectedRoot) 'selected custom compiler path'
        Assert-Equal $false (Test-AilaPathWithinRoot -Path 'D:\oneAPI\compiler\2026.2\bin' -Root $selectedRoot) 'other custom compiler path'
    }

    Invoke-Test 'rejects a lexical child that traverses a junction outside the selected root' {
        $selectedRoot = Join-Path $tempRoot 'junction-selected-root'
        $outsideRoot = Join-Path $tempRoot 'junction-outside-root'
        $realChild = Join-Path $selectedRoot 'real-child'
        $junctionPath = Join-Path $selectedRoot 'escape'
        New-Item -ItemType Directory -Path $realChild,$outsideRoot -Force | Out-Null

        try {
            try {
                New-Item -ItemType Junction -Path $junctionPath -Target $outsideRoot | Out-Null
            }
            catch {
                Write-Host "SKIP junction containment test: junction creation unavailable: $($_.Exception.Message)" -ForegroundColor Yellow
                return
            }

            Assert-Equal $true (Test-AilaPathWithinRoot -Path $realChild -Root $selectedRoot) 'real selected-root child'
            $escapedPath = Join-Path $junctionPath 'nonexistent-tail'
            Assert-Equal $false (Test-AilaPathWithinRoot -Path $escapedPath -Root $selectedRoot) 'junction escape path'
        }
        finally {
            if (Test-Path -LiteralPath $junctionPath) {
                Remove-Item -LiteralPath $junctionPath -Force
            }
        }
    }

    Invoke-Test 'rejects an in-repo build directory junction resolving outside the repo' {
        $outsideBuildRoot = Join-Path $tempRoot 'outside-build-junction-target'
        New-Item -ItemType Directory -Path $outsideBuildRoot -Force | Out-Null
        $sentinelPath = Join-Path $outsideBuildRoot 'must-survive.txt'
        Set-Content -LiteralPath $sentinelPath -Value 'keep' -Encoding UTF8
        $junctionPath = Join-Path $repoRoot ('.aila-build-junction-test-' + [guid]::NewGuid().ToString('N'))

        try {
            try {
                New-Item -ItemType Junction -Path $junctionPath -Target $outsideBuildRoot | Out-Null
            }
            catch {
                Write-Host "SKIP build-dir junction test: junction creation unavailable: $($_.Exception.Message)" -ForegroundColor Yellow
                return
            }

            $caught = $null
            try {
                Assert-AilaPathWithinRepo -RepoRoot $repoRoot -CandidatePath $junctionPath
            }
            catch {
                $caught = $_
            }
            if (-not (Test-Path -LiteralPath $sentinelPath -PathType Leaf)) {
                throw 'Build-dir containment guard removed data through the junction.'
            }
            if ($null -eq $caught) {
                throw "Build-dir containment guard accepted junction '$junctionPath' resolving outside '$repoRoot'."
            }
            if (-not ([string]$caught.Exception.Message).Contains('outside repo')) {
                throw "Build-dir containment guard returned unexpected error: $($caught.Exception.Message)"
            }
        }
        finally {
            if (Test-Path -LiteralPath $junctionPath) {
                Remove-Item -LiteralPath $junctionPath -Force
            }
        }
    }

    Invoke-Test 'removes the UMF transitive TCM path without clearing unrelated oneAPI paths' {
        $oneApiRoot = Join-Path $tempRoot 'oneapi-path-filter'
        $systemPath = Join-Path $tempRoot 'system-bin'
        $tcmPath = Join-Path $oneApiRoot 'tcm\latest\lib'
        $unrelatedPath = Join-Path $oneApiRoot 'mkl\latest\lib'
        $filtered = Remove-AilaManagedOneApiPathSegments -Value ([string]::Join(';', @($systemPath, $tcmPath, $unrelatedPath))) -OneApiRoot $oneApiRoot

        Assert-PathContainsSegment $filtered $systemPath 'oneAPI path filter system path'
        Assert-PathContainsSegment $filtered $unrelatedPath 'oneAPI path filter unrelated component'
        Assert-PathExcludesRoot $filtered (Join-Path $oneApiRoot 'tcm') 'oneAPI path filter transitive TCM path'
    }

    Invoke-Test 'sets process environment entries without leaking test state' {
        $variableName = "AILA_PERF_COMMON_TEST_$([guid]::NewGuid().ToString('N'))"
        $environmentSnapshot = Get-ProcessEnvironmentSnapshot
        try {
            [System.Environment]::SetEnvironmentVariable($variableName, 'before', 'Process')
            Set-AilaProcessEnvironment -Environment @{ $variableName = 'after' }
            Assert-Equal 'after' ([System.Environment]::GetEnvironmentVariable($variableName, 'Process')) 'process environment value'
        }
        finally {
            Restore-ProcessEnvironmentSnapshot -Snapshot $environmentSnapshot
        }
    }

    Invoke-Test 'clears a previously managed environment key when the next stack omits it' {
        $environmentSnapshot = Get-ProcessEnvironmentSnapshot
        try {
            Set-AilaProcessEnvironment -Environment @{ PATH = $env:PATH; DNNLROOT = 'stale-dnnl-root' }
            Set-AilaProcessEnvironment -Environment @{ PATH = $env:PATH }
            Assert-IsNull -Actual ([System.Environment]::GetEnvironmentVariable('DNNLROOT', 'Process')) -Message 'cleared managed DNNLROOT'
        }
        finally {
            Restore-ProcessEnvironmentSnapshot -Snapshot $environmentSnapshot
        }
    }

    Invoke-Test 'clears omitted managed keys after PerfCommon is dot-sourced again' {
        $environmentSnapshot = Get-ProcessEnvironmentSnapshot
        $sentinelName = "AILA_UNRELATED_SENTINEL_$([guid]::NewGuid().ToString('N'))"
        try {
            [System.Environment]::SetEnvironmentVariable($sentinelName, 'keep-me', 'Process')
            Set-AilaProcessEnvironment -Environment @{ PATH = $env:PATH; DNNLROOT = 'stale-after-redot' }
            . (Join-Path $repoRoot 'perf\PerfCommon.ps1')
            Set-AilaProcessEnvironment -Environment @{ PATH = $env:PATH }

            Assert-IsNull -Actual ([System.Environment]::GetEnvironmentVariable('DNNLROOT', 'Process')) -Message 're-dot-source cleared managed DNNLROOT'
            Assert-Equal 'keep-me' ([System.Environment]::GetEnvironmentVariable($sentinelName, 'Process')) 're-dot-source preserves unrelated sentinel'
        }
        finally {
            Restore-ProcessEnvironmentSnapshot -Snapshot $environmentSnapshot
        }
    }

    Invoke-Test 'switches oneapi-2026.1 and oneapi-2026.2 without stale oneAPI paths' {
        $environmentSnapshot = @{}
        [System.Environment]::GetEnvironmentVariables('Process').GetEnumerator() | ForEach-Object {
            $environmentSnapshot[[string]$_.Key] = [string]$_.Value
        }
        $pathVariables = @('PATH', 'LIB', 'INCLUDE', 'CMAKE_PREFIX_PATH', 'PKG_CONFIG_PATH', 'CPATH', 'C_INCLUDE_PATH', 'CPLUS_INCLUDE_PATH')
        $rootVariables = @('CMPLR_ROOT', 'DNNLROOT', 'TBBROOT', 'UMF_ROOT', 'ONEAPI_ROOT')
        $expectedComponents = @{
            PATH                = @('compilerRoot', 'dnnlRoot', 'tbbRoot', 'umfRoot')
            LIB                 = @('compilerRoot', 'dnnlRoot', 'tbbRoot', 'umfRoot')
            INCLUDE             = @('compilerRoot', 'dnnlRoot', 'tbbRoot', 'umfRoot')
            CMAKE_PREFIX_PATH   = @('compilerRoot', 'dnnlRoot', 'tbbRoot')
            PKG_CONFIG_PATH     = @('compilerRoot', 'dnnlRoot', 'tbbRoot')
            CPATH               = @('umfRoot')
            C_INCLUDE_PATH      = @('compilerRoot', 'tbbRoot', 'umfRoot')
            CPLUS_INCLUDE_PATH  = @('compilerRoot', 'tbbRoot', 'umfRoot')
        }

        $assertSelectedStack = {
            param($Selected, $Other, [string]$Label)

            foreach ($variable in $pathVariables) {
                $value = [System.Environment]::GetEnvironmentVariable($variable, 'Process')
                Assert-PathSegmentsUnique $value "$Label $variable"
                foreach ($property in $expectedComponents[$variable]) {
                    Assert-PathContainsRoot $value ([string]$Selected.$property) "$Label $variable selected $property"
                }
                foreach ($property in @('compilerRoot', 'dnnlRoot', 'tbbRoot', 'umfRoot')) {
                    Assert-PathExcludesRoot $value ([string]$Other.$property) "$Label $variable"
                }
            }

            Assert-Equal (Get-NormalizedTestPath $Selected.compilerRoot) (Get-NormalizedTestPath ([System.Environment]::GetEnvironmentVariable('CMPLR_ROOT', 'Process'))) "$Label compiler root"
            Assert-Equal (Get-NormalizedTestPath $Selected.dnnlRoot) (Get-NormalizedTestPath ([System.Environment]::GetEnvironmentVariable('DNNLROOT', 'Process'))) "$Label oneDNN root"
            Assert-Equal (Get-NormalizedTestPath $Selected.tbbRoot) (Get-NormalizedTestPath ([System.Environment]::GetEnvironmentVariable('TBBROOT', 'Process'))) "$Label TBB root"
            Assert-Equal (Get-NormalizedTestPath $Selected.umfRoot) (Get-NormalizedTestPath ([System.Environment]::GetEnvironmentVariable('UMF_ROOT', 'Process'))) "$Label UMF root"
            $oneApiRoot = Split-Path -Parent (Split-Path -Parent $Selected.compilerRoot)
            Assert-Equal (Get-NormalizedTestPath $oneApiRoot) (Get-NormalizedTestPath ([System.Environment]::GetEnvironmentVariable('ONEAPI_ROOT', 'Process'))) "$Label oneAPI root"
        }

        try {
            $config = Get-AilaOneApiStackConfig -RepoRoot $repoRoot
            $firstStack = Get-AilaOneApiStack -Config $config -Name 'oneapi-2026.1'
            $secondStack = Get-AilaOneApiStack -Config $config -Name 'oneapi-2026.2'

            Set-AilaProcessEnvironment -Environment (Get-AilaOneApiStackEnvironment -Stack $firstStack)
            & $assertSelectedStack $firstStack $secondStack '2026.1 first switch'
            $firstSwitchSnapshot = @{}
            foreach ($variable in ($pathVariables + $rootVariables)) {
                $firstSwitchSnapshot[$variable] = [System.Environment]::GetEnvironmentVariable($variable, 'Process')
            }

            Set-AilaProcessEnvironment -Environment (Get-AilaOneApiStackEnvironment -Stack $secondStack)
            & $assertSelectedStack $secondStack $firstStack '2026.2 switch'

            Set-AilaProcessEnvironment -Environment (Get-AilaOneApiStackEnvironment -Stack $firstStack)
            & $assertSelectedStack $firstStack $secondStack '2026.1 second switch'
            foreach ($variable in ($pathVariables + $rootVariables)) {
                Assert-Equal $firstSwitchSnapshot[$variable] ([System.Environment]::GetEnvironmentVariable($variable, 'Process')) "stable repeated 2026.1 $variable"
            }
        }
        finally {
            $currentKeys = @([System.Environment]::GetEnvironmentVariables('Process').Keys | ForEach-Object { [string]$_ })
            foreach ($key in $currentKeys) {
                if (-not $environmentSnapshot.ContainsKey($key)) {
                    Restore-ProcessEnvironmentVariable -Name $key -Value $null
                }
            }
            foreach ($entry in $environmentSnapshot.GetEnumerator()) {
                Restore-ProcessEnvironmentVariable -Name $entry.Key -Value $entry.Value
            }
        }
    }

    Invoke-Test 'ToolchainEnv.ps1 loads standalone under StrictMode without PerfCommon.ps1' {
        $toolchainPath = Join-Path $repoRoot 'tools/common/ToolchainEnv.ps1'
        $result = & {
            Set-StrictMode -Version Latest
            . $toolchainPath
            [pscustomobject]@{
                hasMsvc   = ($null -ne (Get-Command Import-AilaMsvcEnvironment -ErrorAction SilentlyContinue))
                hasOneApi = ($null -ne (Get-Command Import-AilaOneApiEnvironment -ErrorAction SilentlyContinue))
                repoRoot  = Get-AilaToolchainRepoRoot
            }
        }
        Assert-Equal $true $result.hasMsvc 'standalone Import-AilaMsvcEnvironment exported'
        Assert-Equal $true $result.hasOneApi 'standalone Import-AilaOneApiEnvironment exported'
        Assert-Equal $repoRoot $result.repoRoot 'standalone ToolchainEnv repo root'
    }

    Invoke-Test 'Resolve-AilaVisualStudioRoot uses fallback paths and returns null when absent' {
        $fakeVsEmpty = Join-Path $tempRoot 'fake-vs-empty'
        $fakeVsValid = Join-Path $tempRoot 'fake-vs-valid'
        $fakeDevCmdDir = Join-Path $fakeVsValid 'Common7/Tools'
        New-Item -ItemType Directory -Path $fakeVsEmpty,$fakeDevCmdDir -Force | Out-Null
        Set-Content -LiteralPath (Join-Path $fakeDevCmdDir 'VsDevCmd.bat') -Value '@echo off' -Encoding ASCII

        $missingVsWhere = Join-Path $tempRoot 'missing-vswhere.exe'
        $resolved = Resolve-AilaVisualStudioRoot -VsWherePath $missingVsWhere -FallbackRoots @($fakeVsEmpty, $fakeVsValid)
        Assert-Equal $fakeVsValid $resolved 'fallback Visual Studio root'

        $none = Resolve-AilaVisualStudioRoot -VsWherePath $missingVsWhere -FallbackRoots @($fakeVsEmpty)
        Assert-IsNull -Actual $none -Message 'missing Visual Studio root'
    }

    Invoke-Test 'Resolve-AilaVsVarsAllBat locates vcvarsall.bat under resolved Visual Studio root' {
        $fakeVs = Join-Path $tempRoot 'fake-vs-vcvars'
        $vcBuildDir = Join-Path $fakeVs 'VC/Auxiliary/Build'
        New-Item -ItemType Directory -Path $vcBuildDir -Force | Out-Null
        $vcvarsPath = Join-Path $vcBuildDir 'vcvarsall.bat'
        Set-Content -LiteralPath $vcvarsPath -Value '@echo off' -Encoding ASCII

        $missingVsWhere = Join-Path $tempRoot 'missing-vswhere-vcvars.exe'
        $resolved = Resolve-AilaVsVarsAllBat -VsWherePath $missingVsWhere -FallbackRoots @($fakeVs)
        Assert-Equal (Get-NormalizedTestPath $vcvarsPath) (Get-NormalizedTestPath $resolved) 'resolved vcvarsall.bat path'
    }

    Invoke-Test 'Import-AilaMsvcEnvironment rejects missing Visual Studio installation and missing VsDevCmd.bat' {
        $missingVsWhere = Join-Path $tempRoot 'missing-vswhere-import.exe'
        $emptyDir = Join-Path $tempRoot 'empty-vs-root'
        New-Item -ItemType Directory -Path $emptyDir -Force | Out-Null

        Assert-Throws {
            Import-AilaMsvcEnvironment -VsWherePath $missingVsWhere -FallbackRoots @($emptyDir)
        } 'Visual Studio C++ installation is required' 'missing VS installation'

        $noDevCmdVs = Join-Path $tempRoot 'no-devcmd-vs'
        $vcOnlyDir = Join-Path $noDevCmdVs 'VC/Auxiliary/Build'
        New-Item -ItemType Directory -Path $vcOnlyDir -Force | Out-Null
        Set-Content -LiteralPath (Join-Path $vcOnlyDir 'vcvarsall.bat') -Value '@echo off' -Encoding ASCII

        Assert-Throws {
            Import-AilaMsvcEnvironment -VsWherePath $missingVsWhere -FallbackRoots @($noDevCmdVs)
        } 'VsDevCmd.bat not found' 'missing VsDevCmd.bat'
    }

    Invoke-Test 'Import-AilaMsvcEnvironment sets VSLANG and optionally clears compiler flags' {
        $environmentSnapshot = Get-ProcessEnvironmentSnapshot
        try {
            $fakeVs = Join-Path $tempRoot 'fake-vs-import'
            $devCmdDir = Join-Path $fakeVs 'Common7/Tools'
            New-Item -ItemType Directory -Path $devCmdDir -Force | Out-Null
            Set-Content -LiteralPath (Join-Path $devCmdDir 'VsDevCmd.bat') -Value "@echo off`r`nset AILA_TEST_MSVC_MARKER=imported-x64`r`nexit /b 0" -Encoding ASCII
            $missingVsWhere = Join-Path $tempRoot 'missing-vswhere-flags.exe'

            [System.Environment]::SetEnvironmentVariable('CL', '/DTEST', 'Process')
            [System.Environment]::SetEnvironmentVariable('CXXFLAGS', '-O0', 'Process')

            $returnedRoot = Import-AilaMsvcEnvironment -ClearCompilerFlags -VsWherePath $missingVsWhere -FallbackRoots @($fakeVs)
            Assert-Equal $fakeVs $returnedRoot 'Import-AilaMsvcEnvironment returned root'
            Assert-Equal '1033' ([System.Environment]::GetEnvironmentVariable('VSLANG', 'Process')) 'VSLANG set to 1033'
            Assert-Equal 'imported-x64' ([System.Environment]::GetEnvironmentVariable('AILA_TEST_MSVC_MARKER', 'Process')) 'VsDevCmd marker variable imported'
            Assert-IsNull -Actual ([System.Environment]::GetEnvironmentVariable('CL', 'Process')) -Message 'CL cleared'
            Assert-IsNull -Actual ([System.Environment]::GetEnvironmentVariable('CXXFLAGS', 'Process')) -Message 'CXXFLAGS cleared'
        }
        finally {
            Restore-ProcessEnvironmentSnapshot -Snapshot $environmentSnapshot
        }
    }

    Invoke-Test 'Resolve-AilaOclocBinDir prefers versioned ocloc candidate and falls back cleanly' {
        $fakeOneApi = Join-Path $tempRoot 'fake-oneapi-ocloc'
        $compilerRoot = Join-Path $fakeOneApi 'compiler/2026.2'
        $latestBin = Join-Path $fakeOneApi 'ocloc/latest/bin'
        $versionedBin = Join-Path $fakeOneApi 'ocloc/2026.2/bin'
        New-Item -ItemType Directory -Path $compilerRoot,$latestBin -Force | Out-Null

        Assert-IsNull -Actual (Resolve-AilaOclocBinDir -CompilerRoot $compilerRoot) -Message 'missing ocloc.exe'

        Set-Content -LiteralPath (Join-Path $latestBin 'ocloc.exe') -Value 'latest' -Encoding ASCII
        Assert-Equal (Get-NormalizedTestPath $latestBin) (Get-NormalizedTestPath (Resolve-AilaOclocBinDir -CompilerRoot $compilerRoot)) 'latest ocloc fallback'

        New-Item -ItemType Directory -Path $versionedBin -Force | Out-Null
        Set-Content -LiteralPath (Join-Path $versionedBin 'ocloc.exe') -Value 'versioned' -Encoding ASCII
        Assert-Equal (Get-NormalizedTestPath $versionedBin) (Get-NormalizedTestPath (Resolve-AilaOclocBinDir -CompilerRoot $compilerRoot)) 'versioned ocloc preferred'
    }

    Invoke-Test 'Import-AilaOneApiEnvironment applies stack env, prepends ocloc, and enforces RequireOcloc' {
        $environmentSnapshot = Get-ProcessEnvironmentSnapshot
        try {
            $fakeOneApi = Join-Path $tempRoot 'fake-oneapi-import'
            $compilerRoot = Join-Path $fakeOneApi 'compiler/2026.2'
            $dnnlRoot = Join-Path $fakeOneApi 'dnnl/2026.1'
            $tbbRoot = Join-Path $fakeOneApi 'tbb/2023.2'
            $umfRoot = Join-Path $fakeOneApi 'umf/1.2'
            New-Item -ItemType Directory -Path $compilerRoot,$dnnlRoot,$tbbRoot,$umfRoot -Force | Out-Null

            $stacksPath = Join-Path $tempRoot 'synthetic-stacks.json'
            Write-AilaJsonFile -Path $stacksPath -Data ([ordered]@{
                schemaVersion = 1
                stacks = [ordered]@{
                    'synthetic-2026.2' = [ordered]@{
                        role                    = 'candidate'
                        compilerRoot            = $compilerRoot
                        dnnlRoot                = $dnnlRoot
                        tbbRoot                 = $tbbRoot
                        umfRoot                 = $umfRoot
                        expectedCompilerVersion = '2026.2.0'
                        expectedDnnlVersion     = '3.13.2'
                        expectedSyclDll         = 'sycl9.dll'
                    }
                }
            })

            & {
                function Get-AilaOneApiStackEnvironment {
                    param([Parameter(Mandatory = $true)]$Stack)
                    return @{
                        PATH       = $env:PATH
                        CMPLR_ROOT = [string]$Stack.compilerRoot
                        UMF_ROOT   = [string]$Stack.umfRoot
                    }
                }

                Assert-Throws {
                    Import-AilaOneApiEnvironment -RepoRoot $tempRoot -StackName 'synthetic-2026.2' -StacksFile $stacksPath -RequireOcloc
                } 'ocloc.exe was not found' 'RequireOcloc fails when ocloc.exe is missing'

                $oclocBin = Join-Path $fakeOneApi 'ocloc/2026.2/bin'
                New-Item -ItemType Directory -Path $oclocBin -Force | Out-Null
                Set-Content -LiteralPath (Join-Path $oclocBin 'ocloc.exe') -Value 'stub' -Encoding ASCII

                $imported = Import-AilaOneApiEnvironment -RepoRoot $tempRoot -StackName 'synthetic-2026.2' -StacksFile $stacksPath -RequireOcloc
                Assert-Equal 'synthetic-2026.2' $imported.stack.name 'imported stack name'
                Assert-Equal (Get-NormalizedTestPath $oclocBin) (Get-NormalizedTestPath $imported.oclocBin) 'imported ocloc bin'
                Assert-Equal (Get-NormalizedTestPath $compilerRoot) (Get-NormalizedTestPath ([System.Environment]::GetEnvironmentVariable('CMPLR_ROOT', 'Process'))) 'imported CMPLR_ROOT'
                $pathPrefix = ([System.Environment]::GetEnvironmentVariable('PATH', 'Process') -split [System.IO.Path]::PathSeparator)[0]
                Assert-Equal (Get-NormalizedTestPath $oclocBin) (Get-NormalizedTestPath $pathPrefix) 'ocloc prepended to PATH'
            }
        }
        finally {
            Restore-ProcessEnvironmentSnapshot -Snapshot $environmentSnapshot
        }
    }
}
finally {
    if (Test-Path -LiteralPath $tempRoot) {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force
    }
    if (Test-Path -LiteralPath $repoScratch) {
        Remove-Item -LiteralPath $repoScratch -Recurse -Force
    }
}

if ($script:TestFailures.Count -gt 0) {
    $details = ($script:TestFailures | ForEach-Object { " - $_" }) -join [System.Environment]::NewLine
    throw "PerfCommonTests FAIL$([System.Environment]::NewLine)$details"
}

Write-Host 'PerfCommonTests PASS'
