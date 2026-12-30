param(
    [string]$Version = '1.20.1',
    [string]$Destination = '',
    [switch]$Force
)

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not $Destination) {
    $Destination = Join-Path $projectRoot 'third_party\onnxruntime'
}

$headerCheck = Join-Path $Destination 'include\onnxruntime_cxx_api.h'
$libCheck = Join-Path $Destination 'lib\onnxruntime.lib'
$dllCheck = Join-Path $Destination 'bin\onnxruntime.dll'

if ((-not $Force) -and (Test-Path $headerCheck) -and (Test-Path $libCheck) -and (Test-Path $dllCheck)) {
    Write-Output "ONNX Runtime C++ SDK v$Version already provisioned at: $Destination"
    return
}

$url = "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/$Version"
$stagingRoot = Join-Path $projectRoot "third_party\_staging_ort_$Version"
if (Test-Path $stagingRoot) {
    Remove-Item -Recurse -Force $stagingRoot
}
New-Item -ItemType Directory -Force -Path $stagingRoot | Out-Null

$zipPath = Join-Path $stagingRoot "Microsoft.ML.OnnxRuntime.$Version.zip"
$extractDir = Join-Path $stagingRoot 'extracted'

try {
    Write-Output "Downloading Microsoft.ML.OnnxRuntime v$Version from NuGet..."
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -Uri $url -OutFile $zipPath -UseBasicParsing

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $extractDir)

    $srcInclude = Join-Path $extractDir 'build\native\include'
    $srcNative = Join-Path $extractDir 'runtimes\win-x64\native'

    if (-not (Test-Path (Join-Path $srcInclude 'onnxruntime_cxx_api.h'))) {
        throw "Extracted package missing build/native/include/onnxruntime_cxx_api.h"
    }
    if (-not (Test-Path (Join-Path $srcNative 'onnxruntime.lib'))) {
        throw "Extracted package missing runtimes/win-x64/native/onnxruntime.lib"
    }
    if (-not (Test-Path (Join-Path $srcNative 'onnxruntime.dll'))) {
        throw "Extracted package missing runtimes/win-x64/native/onnxruntime.dll"
    }

    if (Test-Path $Destination) {
        Remove-Item -Recurse -Force $Destination
    }
    $destInclude = Join-Path $Destination 'include'
    $destLib = Join-Path $Destination 'lib'
    $destBin = Join-Path $Destination 'bin'

    New-Item -ItemType Directory -Force -Path $destInclude | Out-Null
    New-Item -ItemType Directory -Force -Path $destLib | Out-Null
    New-Item -ItemType Directory -Force -Path $destBin | Out-Null

    Copy-Item -Path (Join-Path $srcInclude '*') -Destination $destInclude -Recurse -Force
    Copy-Item -Path (Join-Path $srcNative '*.lib') -Destination $destLib -Force
    Copy-Item -Path (Join-Path $srcNative '*.dll') -Destination $destBin -Force

    foreach ($licenseDoc in @('LICENSE.txt', 'ThirdPartyNotices.txt', 'Privacy.md')) {
        $candidate = Join-Path $extractDir $licenseDoc
        if (Test-Path $candidate) {
            Copy-Item -Path $candidate -Destination (Join-Path $Destination $licenseDoc) -Force
        }
    }

    Write-Output "Provisioned ONNX Runtime C++ SDK v$Version -> $Destination"
} finally {
    if (Test-Path $stagingRoot) {
        Remove-Item -Recurse -Force $stagingRoot -ErrorAction SilentlyContinue
    }
}
