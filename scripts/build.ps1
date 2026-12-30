param(
    [ValidateSet('Debug', 'Release')]
    [string]$Configuration = 'Release',
    [string]$QtRoot = '',
    [string]$GdalRoot = '',
    [string]$BuildDir = '',
    [switch]$Fresh
)

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $projectRoot

if (-not $BuildDir) {
    $BuildDir = Join-Path $projectRoot 'build'
}

# 1. Locate CMake (prefer PATH, fall back to Visual Studio 2022 bundled CMake via vswhere.exe)
$cmake = $null
$cmakeCmd = Get-Command cmake.exe -ErrorAction SilentlyContinue
if ($cmakeCmd) {
    $cmake = $cmakeCmd.Source
}
$vsInstallPath = $null
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (Test-Path $vswhere) {
    $vsInstallPath = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $cmake -and $vsInstallPath) {
        $candidate = Join-Path $vsInstallPath 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
        if (Test-Path $candidate) {
            $cmake = $candidate
        }
    }
}
if (-not $cmake) {
    throw 'CMake executable not found on PATH or in Visual Studio 2022.'
}

# 2. Auto-detect local Qt6 and GDAL prefixes if not explicitly provided
if (-not $QtRoot) {
    if ($env:QT_ROOT_DIR -and (Test-Path (Join-Path $env:QT_ROOT_DIR 'lib\cmake\Qt6\Qt6Config.cmake'))) {
        $QtRoot = $env:QT_ROOT_DIR
    } else {
        $siblingQt = Join-Path $workspaceRoot '06_环境配置\Qt\6.8.3\msvc2022_64'
        if (Test-Path (Join-Path $siblingQt 'lib\cmake\Qt6\Qt6Config.cmake')) {
            $QtRoot = $siblingQt
        }
    }
}

if (-not $GdalRoot) {
    if ($env:GDAL_ROOT -and (Test-Path (Join-Path $env:GDAL_ROOT 'include\gdal_priv.h'))) {
        $GdalRoot = $env:GDAL_ROOT
    } elseif (Test-Path 'C:\OSGeo4W\include\gdal_priv.h') {
        $GdalRoot = 'C:/OSGeo4W'
    }
}

# 3. Configure CMake when needed (first build, CMakeLists update, or -Fresh)
$cacheFile = Join-Path $BuildDir 'CMakeCache.txt'
$stampFile = Join-Path $BuildDir 'CMakeFiles\generate.stamp'
$cmakeLists = Join-Path $projectRoot 'CMakeLists.txt'

$needsConfigure = $Fresh -or (-not (Test-Path $cacheFile))
if (-not $needsConfigure -and (Test-Path $stampFile)) {
    $needsConfigure = (Get-Item $cmakeLists).LastWriteTimeUtc -gt (Get-Item $stampFile).LastWriteTimeUtc
}

if ($needsConfigure) {
    $configureArgs = @('-S', $projectRoot, '-B', $BuildDir)
    if ($vsInstallPath) {
        $configureArgs += @('-G', 'Visual Studio 17 2022', '-A', 'x64')
    }
    if ($QtRoot) {
        $qtNorm = $QtRoot -replace '\\', '/'
        $configureArgs += "-DCMAKE_PREFIX_PATH=$qtNorm"
    }
    if ($GdalRoot) {
        $gdalNorm = $GdalRoot -replace '\\', '/'
        $configureArgs += "-DGDAL_ROOT=$gdalNorm"
    }
    if ($Fresh -and (Test-Path $cacheFile)) {
        $configureArgs = @('--fresh') + $configureArgs
    }

    & $cmake @configureArgs
    if ($LASTEXITCODE -ne 0) {
        throw "CMake configuration failed with exit code $LASTEXITCODE."
    }
}

# 4. Build all enabled targets in parallel
& $cmake --build $BuildDir --config $Configuration --parallel
if ($LASTEXITCODE -ne 0) {
    throw "Build ($Configuration) failed with exit code $LASTEXITCODE."
}
