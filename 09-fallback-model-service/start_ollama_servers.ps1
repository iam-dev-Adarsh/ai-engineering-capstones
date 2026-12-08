$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RuntimeDir = Join-Path $ProjectDir ".runtime"
New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null

$OllamaCommand = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $OllamaCommand) {
    $DefaultOllama = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path -LiteralPath $DefaultOllama) {
        $OllamaPath = $DefaultOllama
    }
    else {
        throw "Ollama was not found on PATH or in its default per-user install location."
    }
}
else {
    $OllamaPath = $OllamaCommand.Source
}

function Start-OllamaServer {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string]$HostPort
    )

    $PidPath = Join-Path $RuntimeDir "$Name-server.json"
    if (Test-Path $PidPath) {
        $Existing = Get-Content -Raw $PidPath | ConvertFrom-Json
        $Process = Get-Process -Id ([int]$Existing.pid) -ErrorAction SilentlyContinue
        if ($Process) {
            if ($Process.ProcessName -ne "ollama" -or $Existing.host -ne $HostPort) {
                throw "$Name PID record does not match the expected Ollama server. Inspect it before continuing."
            }
            try {
                $null = Invoke-RestMethod -Uri "http://$HostPort/api/tags" -TimeoutSec 2
                Write-Host "$Name Ollama server is already ready at http://$HostPort (PID $($Existing.pid))."
                return
            }
            catch {
                throw "$Name Ollama process PID $($Existing.pid) exists but is not ready at $HostPort."
            }
        }
        Remove-Item -LiteralPath $PidPath
    }

    $Info = New-Object System.Diagnostics.ProcessStartInfo
    $Info.FileName = $OllamaPath
    $Info.Arguments = "serve"
    $Info.UseShellExecute = $false
    $Info.CreateNoWindow = $true
    $Info.RedirectStandardOutput = $true
    $Info.RedirectStandardError = $true
    $Info.EnvironmentVariables["OLLAMA_HOST"] = $HostPort

    $LogPath = Join-Path $RuntimeDir "$Name-server.log"
    $Handler = [System.Diagnostics.DataReceivedEventHandler] {
        param($Sender, $EventArgs)
        if ($EventArgs.Data) {
            [System.IO.File]::AppendAllText(
                $LogPath,
                $EventArgs.Data + [Environment]::NewLine
            )
        }
    }.GetNewClosure()

    $Server = [System.Diagnostics.Process]::Start($Info)
    $Server.add_OutputDataReceived($Handler)
    $Server.add_ErrorDataReceived($Handler)
    $Server.BeginOutputReadLine()
    $Server.BeginErrorReadLine()

    @{
        pid = $Server.Id
        host = $HostPort
        started_utc = [DateTime]::UtcNow.ToString("o")
        executable = $OllamaPath
    } | ConvertTo-Json | Set-Content -Encoding UTF8 $PidPath

    $Deadline = (Get-Date).AddSeconds(30)
    do {
        Start-Sleep -Milliseconds 500
        if ($Server.HasExited) {
            throw "$Name Ollama server exited. See $LogPath"
        }
        try {
            $null = Invoke-RestMethod -Uri "http://$HostPort/api/tags" -TimeoutSec 2
            Write-Host "$Name Ollama server is ready at http://$HostPort (PID $($Server.Id))."
            return
        }
        catch {
            if ((Get-Date) -ge $Deadline) {
                throw "$Name Ollama server did not start at $HostPort. See $LogPath"
            }
        }
    } while ((Get-Date) -lt $Deadline)
}

Start-OllamaServer -Name "main" -HostPort "127.0.0.1:11436"
Start-OllamaServer -Name "cheap" -HostPort "127.0.0.1:11437"

$PreviousHost = $env:OLLAMA_HOST
try {
    $env:OLLAMA_HOST = "127.0.0.1:11436"
    & $OllamaPath pull qwen2.5:3b
    if ($LASTEXITCODE -ne 0) { throw "Failed to pull qwen2.5:3b on the main server." }

    $env:OLLAMA_HOST = "127.0.0.1:11437"
    & $OllamaPath pull gemma3:1b
    if ($LASTEXITCODE -ne 0) { throw "Failed to pull gemma3:1b on the cheap server." }
}
finally {
    if ($null -eq $PreviousHost) {
        Remove-Item Env:\OLLAMA_HOST -ErrorAction SilentlyContinue
    }
    else {
        $env:OLLAMA_HOST = $PreviousHost
    }
}

Write-Host "Both servers and model weights are ready. Keep them running for the capstone."
Write-Host "To stop only the recorded server processes, run .\stop_ollama_servers.ps1"
