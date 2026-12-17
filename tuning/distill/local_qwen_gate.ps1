# Start, stop, or check the lightweight on-demand Qwen3 voice-gate server in Ubuntu-24.04 WSL.
# Starts at ~0 MB GPU VRAM, auto-loads in <1s on first speech, and auto-unloads after 3 min of silence.
# Usage:
#   .\local_qwen_gate.ps1 start                          # default: qwen3-1.7b-lora (71/73, 0.72s reload, +3.7 GB active)
#   .\local_qwen_gate.ps1 start -Model qwen3-0.6b-lora   # ultra-light: 70/73, 0.38s reload, +1.5 GB active
#   .\local_qwen_gate.ps1 status
#   .\local_qwen_gate.ps1 stop
param(
  [ValidateSet("start", "stop", "status")]
  [string]$Action = "status",
  [ValidateSet("qwen3-1.7b-lora", "qwen3-0.6b-lora")]
  [string]$Model = "qwen3-1.7b-lora",
  [int]$IdleUnloadSec = 180,
  [int]$Port = 8094
)

$ErrorActionPreference = "Stop"
$pidFile = Join-Path $PSScriptRoot ".wsl-keepalive.pid"

function Stop-Keepalive {
  if (Test-Path $pidFile) {
    $kp = Get-Content $pidFile -ErrorAction SilentlyContinue
    if ($kp) { Stop-Process -Id ([int]$kp) -Force -ErrorAction SilentlyContinue }
    Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
  }
}

if ($Action -eq "stop") {
  wsl -d Ubuntu-24.04 -u root -- docker rm -f paseo-local-gate 2>$null | Out-Null
  Stop-Keepalive
  Start-Sleep -Milliseconds 500
  Write-Output "Stopped paseo-local-gate and WSL keepalive."
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
  exit 0
}

if ($Action -eq "status") {
  try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
    Write-Output ($h | ConvertTo-Json -Compress)
  } catch {
    Write-Output "paseo-local-gate is not running."
  }
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
  exit 0
}

Stop-Keepalive
$proc = Start-Process -FilePath "wsl.exe" -ArgumentList @("-d", "Ubuntu-24.04", "--", "sleep", "infinity") -WindowStyle Hidden -PassThru
Set-Content -Path $pidFile -Value $proc.Id

wsl -d Ubuntu-24.04 -u root -- docker rm -f paseo-local-gate 2>$null | Out-Null
wsl -d Ubuntu-24.04 -u root -- docker run -d --name paseo-local-gate --gpus all --shm-size=1g -p "127.0.0.1:${Port}:8094" -v /home/brian/models:/models:ro -v /mnt/c/Users/brian/paseo-jev-stt/tuning/distill:/work:ro -e "GATE_MODEL_DIR=/models/distill/$Model" -e "GATE_IDLE_UNLOAD_SEC=$IdleUnloadSec" --entrypoint python3 lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d /work/local_gate_server.py | Out-Null

$t0 = [DateTimeOffset]::UtcNow
for ($i = 0; $i -lt 60; $i++) {
  try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
    if ($h.ok) {
      Write-Output ("READY on http://127.0.0.1:$Port/v1/systemone (model=$Model, idle_unload=${IdleUnloadSec}s) in {0:F1}s (0 MB VRAM until spoken to)" -f ([DateTimeOffset]::UtcNow - $t0).TotalSeconds)
      exit 0
    }
  } catch {}
  Start-Sleep -Milliseconds 300
}
throw "Timed out waiting for paseo-local-gate /health"
