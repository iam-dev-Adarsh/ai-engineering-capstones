$ErrorActionPreference = 'Stop'

$project = Split-Path -Parent $MyInvocation.MyCommand.Path
$tools = Join-Path $project '.tools'
$archive = Join-Path $tools 'ollama-windows-amd64.zip'
$runtime = Join-Path $tools 'ollama'
$url = 'https://github.com/ollama/ollama/releases/download/v0.40.21/ollama-windows-amd64.zip'
$expectedHash = 'fa72024c5efea1161a595d09838e045f2a100feb8ab0c01f4d5b3c9d92c64130'

New-Item -ItemType Directory -Force -Path $tools | Out-Null
if (-not (Test-Path -LiteralPath $archive)) {
    & curl.exe --location --fail --retry 3 --output $archive $url
    if ($LASTEXITCODE -ne 0) {
        throw "Ollama download failed with exit code $LASTEXITCODE"
    }
}

$actualHash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualHash -ne $expectedHash) {
    throw "Ollama archive SHA-256 mismatch: expected $expectedHash, got $actualHash"
}

if (-not (Test-Path -LiteralPath (Join-Path $runtime 'ollama.exe'))) {
    Expand-Archive -LiteralPath $archive -DestinationPath $runtime -Force
}

$executable = Join-Path $runtime 'ollama.exe'
if (-not (Test-Path -LiteralPath $executable)) {
    throw "Ollama executable was not found at $executable"
}

Write-Output "Verified Ollama archive SHA-256: $actualHash"
& $executable --version
