param(
    [ValidateSet('Debug', 'Release')]
    [string]$Configuration = 'Release',
    [string]$QtRoot = '',
    [string]$GdalRoot = '',
    [string]$OutputDir = '',
    [switch]$Zip
)

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $projectRoot
$buildDir = Join-Path $projectRoot 'build'

if (-not $OutputDir) {
    $OutputDir = Join-Path $projectRoot 'dist\OpenRS-Studio'
}

if (-not $QtRoot) {
    $siblingQt = Join-Path $workspaceRoot '06_环境配置\Qt\6.8.3\msvc2022_64'
    if (Test-Path (Join-Path $siblingQt 'bin\windeployqt.exe')) {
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

$exePath = Join-Path $buildDir "$Configuration\OpenRS-Studio.exe"
if (-not (Test-Path $exePath)) {
    $singleExe = Join-Path $buildDir 'OpenRS-Studio.exe'
    if (Test-Path $singleExe) {
        $exePath = $singleExe
    } else {
        & (Join-Path $PSScriptRoot 'build.ps1') -Configuration $Configuration -QtRoot $QtRoot -GdalRoot $GdalRoot
        if (-not (Test-Path $exePath)) {
            throw "OpenRS-Studio.exe not found at '$exePath'."
        }
    }
}

$windeployqt = $null
if ($QtRoot -and (Test-Path (Join-Path $QtRoot 'bin\windeployqt.exe'))) {
    $windeployqt = Join-Path $QtRoot 'bin\windeployqt.exe'
} else {
    $cmd = Get-Command windeployqt.exe -ErrorAction SilentlyContinue
    if ($cmd) { $windeployqt = $cmd.Source }
}
if (-not $windeployqt) {
    throw 'windeployqt.exe not found. Specify -QtRoot or add Qt bin to PATH.'
}

$vsInstallPath = $null
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (Test-Path $vswhere) {
    $vsInstallPath = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
}

# Clean and recreate staging folder
if (Test-Path $OutputDir) {
    Remove-Item -Recurse -Force $OutputDir
}
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$savedPath = $env:PATH
$savedTemp = $env:TEMP
$savedTmp = $env:TMP
$packageTmp = Join-Path $buildDir 'package-tmp'
New-Item -ItemType Directory -Force -Path $packageTmp | Out-Null

try {
    $env:TEMP = $packageTmp
    $env:TMP = $packageTmp
    if ($QtRoot -and (Test-Path (Join-Path $QtRoot 'bin'))) {
        $env:PATH = (Join-Path $QtRoot 'bin') + ';' + $env:PATH
    }

    # 1. Copy primary executable (and optional benchmark tool, license, docs, samples)
    Copy-Item -Path $exePath -Destination (Join-Path $OutputDir 'OpenRS-Studio.exe') -Force

    $benchExe = Join-Path (Split-Path -Parent $exePath) 'openrs_bench.exe'
    if (Test-Path $benchExe) {
        Copy-Item -Path $benchExe -Destination (Join-Path $OutputDir 'openrs_bench.exe') -Force
    }

    foreach ($docFile in @('LICENSE', 'README.md', 'README_EN.md')) {
        $srcDoc = Join-Path $projectRoot $docFile
        if (Test-Path $srcDoc) {
            Copy-Item -Path $srcDoc -Destination (Join-Path $OutputDir $docFile) -Force
        }
    }

    $samplesDir = Join-Path $projectRoot 'samples'
    if (Test-Path $samplesDir) {
        Copy-Item -Path $samplesDir -Destination (Join-Path $OutputDir 'samples') -Recurse -Force
    }

    # 2. Deploy Qt runtime libraries and plugins via windeployqt
    $deployFlag = if ($Configuration -eq 'Debug') { '--debug' } else { '--release' }
    & $windeployqt $deployFlag --no-translations --no-compiler-runtime (Join-Path $OutputDir 'OpenRS-Studio.exe')
    if ($LASTEXITCODE -ne 0) {
        throw "windeployqt failed with exit code $LASTEXITCODE."
    }

    # Include offscreen platform plugin so headless --smoke verification works out of dist/
    if ($QtRoot) {
        $offscreenName = if ($Configuration -eq 'Debug') { 'qoffscreend.dll' } else { 'qoffscreen.dll' }
        $offscreenSrc = Join-Path $QtRoot "plugins\platforms\$offscreenName"
        $platformsDest = Join-Path $OutputDir 'platforms'
        if ((Test-Path $offscreenSrc) -and (Test-Path $platformsDest)) {
            Copy-Item -Path $offscreenSrc -Destination (Join-Path $platformsDest $offscreenName) -Force
        }
    }

    # 3. Bundle MSVC CRT, OpenMP (vcomp140.dll), and ONNX Runtime C++ DLLs
    if ($vsInstallPath -and $Configuration -eq 'Release') {
        $redistRoot = Join-Path $vsInstallPath 'VC\Redist\MSVC'
        if (Test-Path $redistRoot) {
            $crtDirs = Get-ChildItem -Path $redistRoot -Directory -Recurse -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -match 'x64\\Microsoft\.VC\d+\.(CRT|OpenMP)$' }
            foreach ($dir in $crtDirs) {
                Get-ChildItem -Path $dir.FullName -Filter '*.dll' -ErrorAction SilentlyContinue | ForEach-Object {
                    Copy-Item -Path $_.FullName -Destination (Join-Path $OutputDir $_.Name) -Force
                }
            }
        }
    }

    $ortBin = Join-Path $projectRoot 'third_party\onnxruntime\bin'
    if (Test-Path $ortBin) {
        Get-ChildItem -Path $ortBin -Filter '*.dll' -ErrorAction SilentlyContinue | ForEach-Object {
            Copy-Item -Path $_.FullName -Destination (Join-Path $OutputDir $_.Name) -Force
        }
    }

    # 4. Copy GDAL runtime DLL closure and PROJ / GDAL data directories
    if ($GdalRoot -and (Test-Path (Join-Path $GdalRoot 'bin'))) {
        $gdalBin = Join-Path $GdalRoot 'bin'

        $dumpbin = $null
        if ($vsInstallPath) {
            $foundDumpbin = Get-ChildItem -Path (Join-Path $vsInstallPath 'VC\Tools\MSVC') -Recurse -Filter 'dumpbin.exe' -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -like '*Hostx64\x64*' } |
                Select-Object -First 1
            if ($foundDumpbin) { $dumpbin = $foundDumpbin.FullName }
        }

        if ($dumpbin) {
            $visited = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
            $queue = [System.Collections.Generic.Queue[string]]::new()
            $queue.Enqueue((Join-Path $OutputDir 'OpenRS-Studio.exe'))

            while ($queue.Count -gt 0) {
                $currentBinary = $queue.Dequeue()
                $lines = & $dumpbin /dependents $currentBinary 2>$null
                foreach ($line in $lines) {
                    if ($line -match '^\s+([A-Za-z0-9_.\-]+\.dll)\s*$') {
                        $dllName = $Matches[1]
                        if ($visited.Add($dllName)) {
                            $candidateDll = Join-Path $gdalBin $dllName
                            $alreadyBundled = Join-Path $OutputDir $dllName
                            if ((-not (Test-Path $alreadyBundled)) -and (Test-Path $candidateDll)) {
                                Copy-Item -Path $candidateDll -Destination $alreadyBundled -Force
                                $queue.Enqueue($alreadyBundled)
                            }
                        }
                    }
                }
            }
        } else {
            $patterns = @(
                'gdal*.dll', 'proj*.dll', 'geos*.dll', 'tiff*.dll', 'geotiff*.dll',
                'sqlite3*.dll', 'zlib*.dll', 'zstd*.dll', 'libcurl*.dll', 'libexpat*.dll',
                'libpng*.dll', 'jpeg*.dll', 'openjp2*.dll', 'Lerc*.dll', 'deflate*.dll',
                'lzma*.dll', 'iconv*.dll', 'charset*.dll', 'libcrypto*.dll', 'libssl*.dll',
                'webp*.dll', 'freexl*.dll', 'spatialite*.dll', 'libxml2*.dll', 'pcre2*.dll',
                'netcdf*.dll', 'hdf5*.dll', 'szip*.dll', 'xerces*.dll', 'pq*.dll'
            )
            foreach ($pattern in $patterns) {
                Get-ChildItem -Path $gdalBin -Filter $pattern -ErrorAction SilentlyContinue | ForEach-Object {
                    $dest = Join-Path $OutputDir $_.Name
                    if (-not (Test-Path $dest)) {
                        Copy-Item -Path $_.FullName -Destination $dest -Force
                    }
                }
            }
        }

        $projShare = Join-Path $GdalRoot 'share\proj'
        if (Test-Path $projShare) {
            $destProj = Join-Path $OutputDir 'share\proj'
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $destProj) | Out-Null
            Copy-Item -Path $projShare -Destination $destProj -Recurse -Force
        }

        $gdalShare = Join-Path $GdalRoot 'apps\gdal\share\gdal'
        if (-not (Test-Path $gdalShare)) {
            $gdalShare = Join-Path $GdalRoot 'share\gdal'
        }
        if (Test-Path $gdalShare) {
            $destGdal = Join-Path $OutputDir 'share\gdal'
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $destGdal) | Out-Null
            Copy-Item -Path $gdalShare -Destination $destGdal -Recurse -Force
        }
    }

    # 5. Write portable launcher script configuring relative ASCII PROJ_DATA and GDAL_DATA
    #    (avoids ANSI vs UTF-8 path encoding issues in SQLite/PROJ when extracted under non-ASCII folders)
    $launcherContent = @"
@echo off
setlocal
cd /d "%~dp0"
set "PROJ_DATA=share\proj"
set "GDAL_DATA=share\gdal"
set "GDAL_DRIVER_PATH=disable"
start "" "%~dp0OpenRS-Studio.exe" %*
"@
    Set-Content -Path (Join-Path $OutputDir 'Launch-OpenRS-Studio.bat') -Value $launcherContent -Encoding ASCII

    if ($Zip) {
        $zipPath = Join-Path (Split-Path -Parent $OutputDir) 'OpenRS-Studio-v1.0.0-win64.zip'
        if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
        Compress-Archive -Path "$OutputDir\*" -DestinationPath $zipPath
        Write-Output "Created release archive: $zipPath"
    }

    Write-Output "Packaged portable OpenRS-Studio release to: $OutputDir"
} finally {
    $env:PATH = $savedPath
    $env:TEMP = $savedTemp
    $env:TMP = $savedTmp
    if (Test-Path $packageTmp) {
        Remove-Item -Recurse -Force $packageTmp -ErrorAction SilentlyContinue
    }
}
