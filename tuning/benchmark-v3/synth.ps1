Add-Type -AssemblyName System.Speech
$dir = "C:\Users\brian\paseo-jev-stt\tuning\benchmark-v3"
$wavDir = Join-Path $dir "wavs"
New-Item -ItemType Directory -Force -Path $wavDir | Out-Null
$cases = Get-Content (Join-Path $dir "cases.json") -Raw | ConvertFrom-Json

$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.SelectVoice("Microsoft David Desktop")
foreach ($c in $cases) {
  $stepNum = 0
  foreach ($s in $c.steps) {
    $stepNum++
    $fname = "$($c.id)_$stepNum.wav"
    $out = Join-Path $wavDir $fname
    $synth.SetOutputToWaveFile($out)
    $synth.Speak($s.spoken)
    $synth.SetOutputToNull()
    $s | Add-Member -NotePropertyName "wav" -NotePropertyValue $fname -Force
    Write-Output "Generated $fname"
  }
}
$synth.Dispose()
$cases | ConvertTo-Json -Depth 10 | Set-Content (Join-Path $dir "cases.json") -Encoding UTF8
