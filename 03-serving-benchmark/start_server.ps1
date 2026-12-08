param(
    [ValidateSet("fp16", "q8_0", "q4_k_m")]
    [string]$Model = "q4_k_m",

    [ValidateSet("on", "off")]
    [string]$PromptCache = "on",

    [int]$Port = 8080,

    [switch]$ShowMemoryDetails
)

$ErrorActionPreference = "Stop"
$projectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$llamaDir = Join-Path $projectDir ".tools\llama.cpp-b13065"
$serverExe = Join-Path $llamaDir "llama-server.exe"
$modelFiles = @{
    fp16 = "qwen2.5-0.5b-instruct-fp16.gguf"
    q8_0 = "qwen2.5-0.5b-instruct-q8_0.gguf"
    q4_k_m = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
}
$modelPath = Join-Path (Join-Path $projectDir "models") $modelFiles[$Model]

if (-not (Test-Path -LiteralPath $serverExe -PathType Leaf)) {
    throw "llama-server.exe not found: $serverExe"
}
if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
    throw "GGUF model not found: $modelPath"
}
if ($Port -lt 1 -or $Port -gt 65535) {
    throw "Port must be between 1 and 65535."
}

$serverArgs = @(
    "-m", $modelPath,
    "-c", "32768",
    "-np", "8",
    "-t", "8",
    "-tb", "8",
    "-ngl", "0",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--metrics",
    "--api-key", "local"
)
if ($PromptCache -eq "on") {
    $serverArgs += "--cache-prompt"
} else {
    $serverArgs += "--no-cache-prompt"
}
if ($ShowMemoryDetails) {
    $serverArgs += @("-lv", "4")
}

Write-Host "Serving $Model on http://127.0.0.1:$Port (prompt cache $PromptCache)."
Write-Host "Press Ctrl+C to stop the server."
Push-Location $llamaDir
try {
    & $serverExe @serverArgs
    if ($LASTEXITCODE -ne 0) {
        throw "llama-server exited with code $LASTEXITCODE."
    }
} finally {
    Pop-Location
}
