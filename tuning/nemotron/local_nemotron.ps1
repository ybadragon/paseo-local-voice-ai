# Start, stop, or inspect the local Nemotron 3.5 Decision 8B (NVFP4) + Paseo LoRA v2 server in Ubuntu-24.04 WSL.
# Usage:
#   .\local_nemotron.ps1 start
#   .\local_nemotron.ps1 status
#   .\local_nemotron.ps1 stop
param(
  [ValidateSet("start", "stop", "status")]
  [string]$Action = "status",
  [double]$MemFractionStatic = 0.56,
  [int]$ContextLength = 4096,
  [int]$Port = 30000
)

$ErrorActionPreference = "Stop"
$pidFile = Join-Path $PSScriptRoot ".wsl-keepalive.pid"

function Stop-Keepalive {
  if (Test-Path $pidFile) {
    $kp = Get-Content $pidFile -ErrorAction SilentlyContinue
    if ($kp) {
      Stop-Process -Id ([int]$kp) -Force -ErrorAction SilentlyContinue
    }
    Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
  }
}

if ($Action -eq "stop") {
  wsl -d Ubuntu-24.04 -u root -- docker rm -f nemotron-sglang 2>$null | Out-Null
  Stop-Keepalive
  Start-Sleep -Seconds 1
  Write-Output "Stopped nemotron-sglang and WSL keepalive."
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
  exit 0
}

if ($Action -eq "status") {
  $c = wsl -d Ubuntu-24.04 -u root -- docker ps --filter "name=nemotron-sglang" --format "{{.Names}} | {{.Status}} | {{.Ports}}"
  if ($c) { Write-Output $c } else { Write-Output "nemotron-sglang is not running." }
  try {
    $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2 -UseBasicParsing
    Write-Output "Health: HTTP $($r.StatusCode)"
  } catch {
    Write-Output "Health: unreachable"
  }
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
  exit 0
}

# start
Stop-Keepalive
# Hold Ubuntu-24.04 WSL open so Windows does not auto-terminate the distro after 8s idle
$proc = Start-Process -FilePath "wsl.exe" -ArgumentList @("-d", "Ubuntu-24.04", "--", "sleep", "infinity") -WindowStyle Hidden -PassThru
Set-Content -Path $pidFile -Value $proc.Id

$cmd = @"
set -e
mkdir -p /root/.cache/sglang-nemotron
docker rm -f nemotron-sglang >/dev/null 2>&1 || true
docker run -d --name nemotron-sglang --gpus all --shm-size=1g -p 127.0.0.1:${Port}:30000 \
  -v /home/brian/models/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4:/model:ro \
  -v /home/brian/models/nemotron-paseo-lora:/lora:ro \
  -v /root/.cache/sglang-nemotron:/root/.cache \
  lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d \
  sglang serve \
  --model-path /model \
  --served-model-name nemotron \
  --lora-paths paseo=/lora \
  --host 0.0.0.0 --port 30000 \
  --context-length ${ContextLength} --max-prefill-tokens ${ContextLength} \
  --mem-fraction-static ${MemFractionStatic}
"@
$cmd -replace "`r`n", "`n" | wsl -d Ubuntu-24.04 -u root -- bash -s

$t0 = [DateTimeOffset]::UtcNow
for ($i = 0; $i -lt 150; $i++) {
  try {
    $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2 -UseBasicParsing
    if ($r.StatusCode -eq 200) {
      Write-Output ("READY on http://127.0.0.1:$Port/v1/systemone (model=nemotron:paseo) in {0:F1}s" -f ([DateTimeOffset]::UtcNow - $t0).TotalSeconds)
      nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
      exit 0
    }
  } catch {}
  Start-Sleep -Seconds 2
}
throw "Timed out waiting for nemotron-sglang to pass /health"
