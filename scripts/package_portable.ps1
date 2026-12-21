<#
.SYNOPSIS
  Packages builds\AssetLens-v<version>-win64-portable.zip with strict allowlist exclusions.
#>
param(
    [string]$BinDir = "",
    [string]$OutZip = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Split-Path -Parent $ScriptDir
$TauriConf = Get-Content (Join-Path $Root "src-tauri\tauri.conf.json") -Raw | ConvertFrom-Json
$Version = [string]$TauriConf.version
$ProductName = [string]$TauriConf.productName

# Cross-check Cargo.toml version matches tauri.conf.json
$CargoText = Get-Content (Join-Path $Root "src-tauri\Cargo.toml") -Raw
if ($CargoText -match '(?m)^version\s*=\s*"([^"]+)"') {
    $CargoVersion = $Matches[1]
    if ($CargoVersion -ne $Version) {
        throw "Version mismatch: Cargo.toml ($CargoVersion) != tauri.conf.json ($Version)"
    }
}

if ([string]::IsNullOrWhiteSpace($BinDir)) {
    $BinDir = Join-Path $Root "builds\current-build"
}
if ([string]::IsNullOrWhiteSpace($OutZip)) {
    $OutZip = Join-Path $Root "builds\$ProductName-v$Version-win64-portable.zip"
}

$ExePath = Join-Path $BinDir "assetlens.exe"
$DmlPath = Join-Path $BinDir "DirectML.dll"
if (-not (Test-Path -LiteralPath $ExePath)) { throw "Missing binary: $ExePath" }
if (-not (Test-Path -LiteralPath $DmlPath)) { throw "Missing runtime DLL: $DmlPath" }

$StageDir = Join-Path $env:TEMP ("assetlens_pkg_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null

try {
    Copy-Item -LiteralPath $ExePath -Destination (Join-Path $StageDir "assetlens.exe")
    Copy-Item -LiteralPath $DmlPath -Destination (Join-Path $StageDir "DirectML.dll")
    foreach ($f in @("LICENSE", "THIRD_PARTY_NOTICES.md", "README.md")) {
        $src = Join-Path $Root $f
        if (Test-Path -LiteralPath $src) {
            Copy-Item -LiteralPath $src -Destination (Join-Path $StageDir $f)
        }
    }

    $StageScripts = Join-Path $StageDir "scripts"
    New-Item -ItemType Directory -Path $StageScripts -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $Root "scripts\download_models.ps1") -Destination (Join-Path $StageScripts "download_models.ps1")

    # Copy ONLY non-ONNX model metadata/tokenizer JSONs
    $StageModels = Join-Path $StageDir "models"
    New-Item -ItemType Directory -Path $StageModels -Force | Out-Null
    foreach ($jf in @("tokenizer.json", "category_classes.json")) {
        $src = Join-Path $Root "models\$jf"
        if (Test-Path -LiteralPath $src) {
            Copy-Item -LiteralPath $src -Destination (Join-Path $StageModels $jf)
        }
    }
    $ShapeRoot = Join-Path $Root "models\shape"
    if (Test-Path -LiteralPath $ShapeRoot) {
        Get-ChildItem -Path $ShapeRoot -Directory | ForEach-Object {
            $subName = $_.Name
            $subDest = Join-Path $StageModels "shape\$subName"
            $jsons = Get-ChildItem -Path $_.FullName -File -Filter "*.json"
            if ($jsons.Count -gt 0) {
                New-Item -ItemType Directory -Path $subDest -Force | Out-Null
                foreach ($j in $jsons) {
                    Copy-Item -LiteralPath $j.FullName -Destination (Join-Path $subDest $j.Name)
                }
            }
        }
    }

    # Generate SHA256SUMS.txt for all staged files
    $SumLines = @()
    Get-ChildItem -Path $StageDir -Recurse -File | Sort-Object FullName | ForEach-Object {
        $rel = $_.FullName.Substring($StageDir.Length + 1).Replace('\', '/')
        $hash = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        $SumLines += "$hash  $rel"
    }
    $SumPath = Join-Path $StageDir "SHA256SUMS.txt"
    [System.IO.File]::WriteAllLines($SumPath, $SumLines, (New-Object System.Text.UTF8Encoding($false)))

    $OutParent = Split-Path -Parent $OutZip
    if (-not (Test-Path -LiteralPath $OutParent)) {
        New-Item -ItemType Directory -Path $OutParent -Force | Out-Null
    }
    if (Test-Path -LiteralPath $OutZip) {
        Remove-Item -LiteralPath $OutZip -Force
    }
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zipOut = [System.IO.Compression.ZipFile]::Open($OutZip, [System.IO.Compression.ZipArchiveMode]::Create)
    try {
        Get-ChildItem -Path $StageDir -Recurse -File | Sort-Object FullName | ForEach-Object {
            $rel = $_.FullName.Substring($StageDir.Length + 1).Replace('\', '/')
            [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zipOut, $_.FullName, $rel, [System.IO.Compression.CompressionLevel]::Optimal)
        }
    } finally {
        $zipOut.Dispose()
    }

    # Strict exclusion audit on produced zip
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [System.IO.Compression.ZipFile]::OpenRead($OutZip)
    try {
        $bad = @()
        $entries = @()
        foreach ($e in $zip.Entries) {
            $n = $e.FullName.Replace('\', '/')
            $entries += $n
            if ($n -match '(^|/)(data|sessions|eval_swarm|\.agents)(/|$)' -or
                $n -match '(^|/)\.env' -or
                $n -match '(^|/)AGENTS\.md$' -or
                $n -match '\.(onnx|log|session)$') {
                $bad += $n
            }
        }
        if ($bad.Count -gt 0) {
            throw "Forbidden files leaked into portable zip: $($bad -join ', ')"
        }
        $zipMB = [math]::Round(((Get-Item -LiteralPath $OutZip).Length / 1MB), 2)
        Write-Host "PACKAGE_OK: $OutZip ($zipMB MB, $($entries.Count) entries)"
        $entries | Sort-Object | ForEach-Object { Write-Host "  $_" }
    } finally {
        $zip.Dispose()
    }
} finally {
    if (Test-Path -LiteralPath $StageDir) {
        Remove-Item -LiteralPath $StageDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
