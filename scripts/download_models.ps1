<#
.SYNOPSIS
  Verifies or downloads AssetLens FP16 ONNX model weights into models\.
.DESCRIPTION
  Non-interactive, resumable, commit-pinned setup script.
  Run with -VerifyOnly to check existing local weights with 0 bytes downloaded.
#>
param(
    [string]$ModelsDir = "",
    [switch]$VerifyOnly
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($ModelsDir)) {
    $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    $ModelsDir = Join-Path (Split-Path -Parent $ScriptDir) "models"
}

$Models = @(
    @{
        Name         = "CLIP ViT-L/14@336 Vision FP16 (MIT)"
        RelPath      = "clip_vit_l14_336_vision.onnx"
        LocalSha256  = "2c939f7abb9d65d5be08fe0ca53fbd8f2aad454f99c161e18de380c7184921eb"
        Url          = "https://huggingface.co/Xenova/clip-vit-large-patch14-336/resolve/2e62e9b1fb2cc5e0ed013d49bb2c467c5502fe02/onnx/vision_model_fp16.onnx"
        RemoteSha256 = "c239ad31ae2ef2cad521633a4fb673b822c734acaa24db19322ad9acd75787f9"
        RemoteBytes  = 609348786
    },
    @{
        Name         = "CLIP ViT-L/14@336 Text FP16 (MIT)"
        RelPath      = "clip_vit_l14_336_text.onnx"
        LocalSha256  = "496b7f8851911c5f2d4f003d6d75c47df325e707e2e116ae810b468aee941fa8"
        Url          = "https://huggingface.co/Xenova/clip-vit-large-patch14-336/resolve/2e62e9b1fb2cc5e0ed013d49bb2c467c5502fe02/onnx/text_model_fp16.onnx"
        RemoteSha256 = "8c618a36769d0613797ac7f401b0adada87eb861313e2e775da8e36fdf2c2ca4"
        RemoteBytes  = 247784246
    },
    @{
        Name         = "DINOv2-with-registers-Large FP16 (Apache-2.0)"
        RelPath      = "shape\dinov2-with-registers-large\model.fp16.onnx"
        LocalSha256  = "493465a05ad64ba97595a96a0ddb522722c42a9c9bf7902189bf7c919c509917"
        Url          = "https://huggingface.co/onnx-community/dinov2-with-registers-large/resolve/e91ea061a0cb94e6bb9d4b6d8d55ba2bba2287d3/onnx/model_fp16.onnx"
        RemoteSha256 = "eb7a8eed9e7b156293895082de172f3ebf2f4ed89d14559edfc0fb0c61ef03ac"
        RemoteBytes  = 609319098
    },
    @{
        Name         = "BiRefNet-Lite-512 FP16 (MIT)"
        RelPath      = "shape\birefnet-lite-512\model.fp16.onnx"
        LocalSha256  = "fd6779e0dc3edafd6aa6d399a9d6f57b8b69fff3c54d0a65f9a310b641417c7e"
        Url          = "https://huggingface.co/studioludens/birefnet-lite-512/resolve/962e67969ec6acec9c19fab76acee4f5e22e990c/onnx/model_fp16.onnx"
        RemoteSha256 = "eff9216bb2f9d3f023d9c2b7196845a7485739ab1f231593633e4d2344ffc516"
        RemoteBytes  = 98484532
    }
)

$Verified = 0; $Downloaded = 0; $Missing = 0
foreach ($m in $Models) {
    $dest = Join-Path $ModelsDir $m.RelPath
    $parent = Split-Path -Parent $dest
    if (Test-Path -LiteralPath $dest) {
        $hash = (Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($hash -eq $m.RemoteSha256 -or $hash -eq $m.LocalSha256) {
            Write-Host "[OK]   $($m.RelPath) (sha256=$hash)"
            $Verified++
            continue
        }
        Write-Host "[WARN] $($m.RelPath) SHA-256 mismatch: got $hash"
        if ($VerifyOnly) { $Missing++; continue }
    } elseif ($VerifyOnly) {
        Write-Host "[MISS] $($m.RelPath) (not present)"
        $Missing++
        continue
    }

    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    $part = "$dest.part"
    Write-Host "[DL]   $($m.Name) -> $($m.RelPath)"
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        & curl.exe -fL --retry 3 --retry-delay 3 -C - -o $part $m.Url
        if ($LASTEXITCODE -ne 0) { throw "curl failed downloading $($m.Url) (exit $LASTEXITCODE)" }
    } else {
        $ProgressPreference = "SilentlyContinue"
        Invoke-WebRequest -Uri $m.Url -OutFile $part -UseBasicParsing
    }
    $dlHash = (Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($dlHash -ne $m.RemoteSha256 -and $dlHash -ne $m.LocalSha256) {
        Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue
        throw "SHA-256 mismatch for $($m.RelPath): expected $($m.RemoteSha256), got $dlHash"
    }
    Move-Item -LiteralPath $part -Destination $dest -Force
    Write-Host "[DONE] $($m.RelPath) (sha256=$dlHash)"
    $Verified++
    $Downloaded++
}
Write-Host "SUMMARY: verified=$Verified/$($Models.Count) downloaded=$Downloaded missing=$Missing"
if ($Missing -gt 0) { exit 1 }