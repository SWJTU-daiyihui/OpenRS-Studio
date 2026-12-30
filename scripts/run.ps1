param(
    [ValidateSet('Debug', 'Release')]
    [string]$Configuration = 'Release',
    [switch]$Test,
    [switch]$Bench,
    [string]$BenchOutput = '',
    [switch]$Smoke,
    [switch]$Rgb,
    [switch]$Metadata,
    [switch]$Spectral,
    [switch]$Legend,
    [ValidateSet('', 'dark', 'light')]
    [string]$Theme = '',
    [string]$Raster = '',
    [string]$SwipeRaster = '',
    [string]$SwipeRatio = '',
    [string]$OverlayVector = '',
    [string]$ExportMap = '',
    [string]$MapTitle = '',
    [string]$Pipeline = '',
    [string]$InputRaster = '',
    [string]$BatchDir = '',
    [string]$OutputDir = '',
    [string]$Screenshot = '',
    [string]$QtRoot = '',
    [string]$GdalRoot = '',
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AppArgs
)

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $projectRoot
$buildDir = Join-Path $projectRoot 'build'
$ortBin = Join-Path $projectRoot 'third_party\onnxruntime\bin'

if (-not $QtRoot) {
    $siblingQt = Join-Path $workspaceRoot '06_环境配置\Qt\6.8.3\msvc2022_64'
    if (Test-Path (Join-Path $siblingQt 'bin')) {
        $QtRoot = $siblingQt
    }
}
if (-not $GdalRoot) {
    if ($env:GDAL_ROOT -and (Test-Path (Join-Path $env:GDAL_ROOT 'bin'))) {
        $GdalRoot = $env:GDAL_ROOT
    } elseif (Test-Path 'C:\OSGeo4W\bin') {
        $GdalRoot = 'C:\OSGeo4W'
    }
}

function Resolve-BuildBinary([string]$name) {
    $multiConfig = Join-Path $buildDir "$Configuration\$name"
    if (Test-Path $multiConfig) { return $multiConfig }
    $singleConfig = Join-Path $buildDir $name
    if (Test-Path $singleConfig) { return $singleConfig }
    throw "Executable '$name' not found under '$buildDir'. Run scripts/build.ps1 first."
}

$savedEnv = @{}
$managedVars = @(
    'TEMP', 'TMP', 'PATH', 'PROJ_DATA', 'GDAL_DATA', 'GDAL_DRIVER_PATH',
    'QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_QPA_PLATFORM'
)
foreach ($varName in $managedVars) {
    $savedEnv[$varName] = [Environment]::GetEnvironmentVariable($varName, 'Process')
}

try {
    $pathPrefix = @()
    if (Test-Path $ortBin) {
        $pathPrefix += $ortBin
    }
    if ($QtRoot -and (Test-Path (Join-Path $QtRoot 'bin'))) {
        $pathPrefix += (Join-Path $QtRoot 'bin')
        $env:QT_PLUGIN_PATH = Join-Path $QtRoot 'plugins'
        $env:QT_QPA_PLATFORM_PLUGIN_PATH = Join-Path $QtRoot 'plugins\platforms'
    }
    if ($GdalRoot -and (Test-Path (Join-Path $GdalRoot 'bin'))) {
        $pathPrefix += (Join-Path $GdalRoot 'bin')
        $projShare = Join-Path $GdalRoot 'share\proj'
        if (Test-Path $projShare) { $env:PROJ_DATA = $projShare }
        $gdalShare = Join-Path $GdalRoot 'apps\gdal\share\gdal'
        if (Test-Path $gdalShare) {
            $env:GDAL_DATA = $gdalShare
        } elseif (Test-Path (Join-Path $GdalRoot 'share\gdal')) {
            $env:GDAL_DATA = Join-Path $GdalRoot 'share\gdal'
        }
        $env:GDAL_DRIVER_PATH = 'disable'
    }
    if ($pathPrefix.Count -gt 0) {
        $env:PATH = ($pathPrefix -join ';') + ';' + $env:PATH
    }
    if (-not $env:QT_QPA_PLATFORM) {
        $env:QT_QPA_PLATFORM = 'windows'
    }

    if ($Test) {
        $env:QT_QPA_PLATFORM = 'offscreen'
        $validationTemp = Join-Path $buildDir 'validation-tmp'
        New-Item -ItemType Directory -Force -Path $validationTemp | Out-Null
        $env:TEMP = $validationTemp
        $env:TMP = $validationTemp

        $ctest = $null
        $ctestCmd = Get-Command ctest.exe -ErrorAction SilentlyContinue
        if ($ctestCmd) { $ctest = $ctestCmd.Source }
        if (-not $ctest) {
            $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
            if (Test-Path $vswhere) {
                $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
                if ($vs) {
                    $candidate = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\ctest.exe'
                    if (Test-Path $candidate) { $ctest = $candidate }
                }
            }
        }
        if ($ctest) {
            & $ctest --test-dir $buildDir -C $Configuration --output-on-failure
        } else {
            $testExe = Resolve-BuildBinary 'openrs_tests.exe'
            Push-Location $projectRoot
            try { & $testExe @AppArgs } finally { Pop-Location }
        }
        if ($LASTEXITCODE -ne 0) { throw "Tests failed with exit code $LASTEXITCODE." }
        return
    }

    if ($Bench) {
        $env:QT_QPA_PLATFORM = 'offscreen'
        $validationTemp = Join-Path $buildDir 'validation-tmp'
        New-Item -ItemType Directory -Force -Path $validationTemp | Out-Null
        $env:TEMP = $validationTemp
        $env:TMP = $validationTemp

        $benchExe = Resolve-BuildBinary 'openrs_bench.exe'
        $benchArgs = @()
        if ($BenchOutput) {
            if ([System.IO.Path]::IsPathRooted($BenchOutput)) {
                $outPath = $BenchOutput
            } else {
                $outPath = Join-Path $projectRoot $BenchOutput
            }
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $outPath) | Out-Null
            $benchArgs += @('--output', $outPath)
        }
        if ($AppArgs) { $benchArgs += $AppArgs }
        Push-Location $projectRoot
        try { & $benchExe @benchArgs } finally { Pop-Location }
        if ($LASTEXITCODE -ne 0) { throw "Benchmark failed with exit code $LASTEXITCODE." }
        return
    }

    $appExe = Resolve-BuildBinary 'OpenRS-Studio.exe'
    $launchArgs = @()
    if ($Raster) { $launchArgs += @('--raster', $Raster) }
    if ($SwipeRaster) { $launchArgs += @('--swipe-raster', $SwipeRaster) }
    if ($SwipeRatio) { $launchArgs += @('--swipe-ratio', $SwipeRatio) }
    if ($OverlayVector) { $launchArgs += @('--overlay-vector', $OverlayVector) }
    if ($Rgb) { $launchArgs += '--rgb' }
    if ($Metadata) { $launchArgs += '--show-metadata' }
    if ($Spectral) { $launchArgs += '--show-spectral' }
    if ($Legend) { $launchArgs += '--show-legend' }
    if ($Theme) { $launchArgs += @('--theme', $Theme) }
    if ($Pipeline) { $launchArgs += @('--pipeline', $Pipeline) }
    if ($InputRaster) { $launchArgs += @('--input', $InputRaster) }
    if ($BatchDir) { $launchArgs += @('--batch-dir', $BatchDir) }
    if ($OutputDir) { $launchArgs += @('--output-dir', $OutputDir) }
    if ($ExportMap) {
        if ([System.IO.Path]::IsPathRooted($ExportMap)) { $mapOut = $ExportMap }
        else { $mapOut = Join-Path $projectRoot $ExportMap }
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $mapOut) | Out-Null
        $launchArgs += @('--export-map', $mapOut)
    }
    if ($MapTitle) { $launchArgs += @('--map-title', $MapTitle) }

    $rawHeadless = $AppArgs -and (
        ($AppArgs -contains '--smoke') -or
        ($AppArgs -contains '--pipeline') -or
        ($AppArgs -contains '--export-map')
    )
    if ($Smoke -or $Pipeline -or $ExportMap -or $rawHeadless) {
        $env:QT_QPA_PLATFORM = 'offscreen'
        $validationTemp = Join-Path $buildDir 'validation-tmp'
        New-Item -ItemType Directory -Force -Path $validationTemp | Out-Null
        $env:TEMP = $validationTemp
        $env:TMP = $validationTemp
    }

    if ($Smoke) {
        $launchArgs += '--smoke'
        if ($Screenshot) {
            if ([System.IO.Path]::IsPathRooted($Screenshot)) {
                $shotPath = $Screenshot
            } else {
                $shotPath = Join-Path $projectRoot $Screenshot
            }
        } else {
            $shotPath = Join-Path $projectRoot 'artifacts\smoke-preview.png'
        }
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $shotPath) | Out-Null
        $launchArgs += @('--screenshot', $shotPath)
    } elseif ($Screenshot) {
        if ([System.IO.Path]::IsPathRooted($Screenshot)) {
            $shotPath = $Screenshot
        } else {
            $shotPath = Join-Path $projectRoot $Screenshot
        }
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $shotPath) | Out-Null
        $launchArgs += @('--screenshot', $shotPath)
    }

    if ($AppArgs) {
        $launchArgs += $AppArgs
    }

    Push-Location $projectRoot
    try {
        & $appExe @launchArgs
    } finally {
        Pop-Location
    }
    if ($LASTEXITCODE -ne 0) {
        throw "OpenRS-Studio exited with code $LASTEXITCODE."
    }
} finally {
    foreach ($key in $savedEnv.Keys) {
        [Environment]::SetEnvironmentVariable($key, $savedEnv[$key], 'Process')
    }
}
