Add-Type -AssemblyName System.Speech
$dir = "C:\Users\brian\paseo-jev-stt\tuning\benchmark-v2"
$wavDir = Join-Path $dir "wavs"
New-Item -ItemType Directory -Force -Path $wavDir | Out-Null
$cases = Get-Content (Join-Path $dir "cases.json") -Raw | ConvertFrom-Json

function Write-Resampled24kWav([string]$srcPath, [string]$dstPath, [double]$gain = 1.0) {
  $buf = [System.IO.File]::ReadAllBytes($srcPath)
  $srcRate = [BitConverter]::ToInt32($buf, 24)
  # Locate 'data' chunk
  $pos = 12
  while ($pos -lt $buf.Length - 8) {
    $id = [System.Text.Encoding]::ASCII.GetString($buf, $pos, 4)
    $sz = [BitConverter]::ToInt32($buf, $pos + 4)
    if ($id -eq "data") { $dataOff = $pos + 8; $dataBytes = $sz; break }
    $pos += 8 + $sz
  }
  $srcSamples = [int]($dataBytes / 2)
  $dstSamples = [int][Math]::Round(($srcSamples * 24000.0) / $srcRate)
  $out = New-Object byte[] (44 + $dstSamples * 2)
  [System.Text.Encoding]::ASCII.GetBytes("RIFF").CopyTo($out, 0)
  [BitConverter]::GetBytes([int](36 + $dstSamples * 2)).CopyTo($out, 4)
  [System.Text.Encoding]::ASCII.GetBytes("WAVEfmt ").CopyTo($out, 8)
  [BitConverter]::GetBytes([int]16).CopyTo($out, 16)
  [BitConverter]::GetBytes([int16]1).CopyTo($out, 20)
  [BitConverter]::GetBytes([int16]1).CopyTo($out, 22)
  [BitConverter]::GetBytes([int]24000).CopyTo($out, 24)
  [BitConverter]::GetBytes([int]48000).CopyTo($out, 28)
  [BitConverter]::GetBytes([int16]2).CopyTo($out, 32)
  [BitConverter]::GetBytes([int16]16).CopyTo($out, 34)
  [System.Text.Encoding]::ASCII.GetBytes("data").CopyTo($out, 36)
  [BitConverter]::GetBytes([int]($dstSamples * 2)).CopyTo($out, 40)

  for ($i = 0; $i -lt $dstSamples; $i++) {
    $fpos = ($i * $srcRate) / 24000.0
    $i0 = [Math]::Min($srcSamples - 1, [int][Math]::Floor($fpos))
    $i1 = [Math]::Min($srcSamples - 1, $i0 + 1)
    $frac = $fpos - $i0
    $s0 = [BitConverter]::ToInt16($buf, $dataOff + $i0 * 2)
    $s1 = [BitConverter]::ToInt16($buf, $dataOff + $i1 * 2)
    $val = [int][Math]::Round(($s0 + ($s1 - $s0) * $frac) * $gain)
    if ($val -gt 32767) { $val = 32767 }
    if ($val -lt -32768) { $val = -32768 }
    [BitConverter]::GetBytes([int16]$val).CopyTo($out, 44 + $i * 2)
  }
  [System.IO.File]::WriteAllBytes($dstPath, $out)
}

function Write-Silence24kWav([string]$dstPath, [int]$ms = 1400, [int]$noiseAmp = 35) {
  $n = [int][Math]::Round((24000.0 * $ms) / 1000.0)
  $out = New-Object byte[] (44 + $n * 2)
  [System.Text.Encoding]::ASCII.GetBytes("RIFF").CopyTo($out, 0)
  [BitConverter]::GetBytes([int](36 + $n * 2)).CopyTo($out, 4)
  [System.Text.Encoding]::ASCII.GetBytes("WAVEfmt ").CopyTo($out, 8)
  [BitConverter]::GetBytes([int]16).CopyTo($out, 16)
  [BitConverter]::GetBytes([int16]1).CopyTo($out, 20)
  [BitConverter]::GetBytes([int16]1).CopyTo($out, 22)
  [BitConverter]::GetBytes([int]24000).CopyTo($out, 24)
  [BitConverter]::GetBytes([int]48000).CopyTo($out, 28)
  [BitConverter]::GetBytes([int16]2).CopyTo($out, 32)
  [BitConverter]::GetBytes([int16]16).CopyTo($out, 34)
  [System.Text.Encoding]::ASCII.GetBytes("data").CopyTo($out, 36)
  [BitConverter]::GetBytes([int]($n * 2)).CopyTo($out, 40)
  $rng = New-Object System.Random 42
  for ($i = 0; $i -lt $n; $i++) {
    $v = [int16]($rng.Next(-$noiseAmp, $noiseAmp + 1))
    [BitConverter]::GetBytes($v).CopyTo($out, 44 + $i * 2)
  }
  [System.IO.File]::WriteAllBytes($dstPath, $out)
}

$tmp = Join-Path $env:TEMP "paseo_sapi_tmp.wav"
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer

foreach ($c in $cases) {
  foreach ($s in $c.steps) {
    $out = Join-Path $wavDir $s.wav
    if ($s.PSObject.Properties["silenceMs"]) {
      Write-Silence24kWav $out $s.silenceMs $s.noiseAmp
    } else {
      $voice = if ($s.voice -eq "Zira") { "Microsoft Zira Desktop" } else { "Microsoft David Desktop" }
      $synth.SelectVoice($voice)
      $synth.Rate = if ($s.PSObject.Properties["rate"]) { [int]$s.rate } else { 0 }
      $synth.SetOutputToWaveFile($tmp)
      $synth.Speak($s.spoken)
      $synth.SetOutputToNull()
      $gain = if ($s.PSObject.Properties["gain"]) { [double]$s.gain } else { 1.0 }
      Write-Resampled24kWav $tmp $out $gain
    }
    Write-Output "Generated $($s.wav)"
  }
}
$synth.Dispose()
Remove-Item $tmp -ErrorAction SilentlyContinue
