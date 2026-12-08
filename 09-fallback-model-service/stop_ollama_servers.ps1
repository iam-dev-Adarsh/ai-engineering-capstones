$ErrorActionPreference = "Stop"
$RuntimeDir = Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) ".runtime"

foreach ($Name in @("main", "cheap")) {
    $PidPath = Join-Path $RuntimeDir "$Name-server.json"
    if (-not (Test-Path $PidPath)) {
        Write-Host "No recorded $Name server."
        continue
    }

    $Record = Get-Content -Raw $PidPath | ConvertFrom-Json
    $Process = Get-Process -Id ([int]$Record.pid) -ErrorAction SilentlyContinue
    if ($Process) {
        if ($Process.ProcessName -ne "ollama") {
            throw "PID $($Record.pid) no longer identifies an Ollama process. Refusing to stop it."
        }
        Stop-Process -Id ([int]$Record.pid)
        Write-Host "Stopped $Name Ollama server PID $($Record.pid)."
    }
    Remove-Item -LiteralPath $PidPath
}
