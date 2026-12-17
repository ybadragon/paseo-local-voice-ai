Add-Type -AssemblyName System.Speech
$wavDir = "C:\Users\brian\paseo-jev-stt\tuning\wavs"
New-Item -ItemType Directory -Force -Path $wavDir | Out-Null
$cases = Get-Content "C:\Users\brian\paseo-jev-stt\tuning\cases.json" -Raw | ConvertFrom-Json

$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.Rate = 0
foreach ($c in $cases) {
  foreach ($s in $c.steps) {
    $out = Join-Path $wavDir $s.wav
    $synth.SetOutputToWaveFile($out)
    $synth.Speak($s.spoken)
    Write-Output "Generated $($s.wav)"
  }
}
$synth.Dispose()
