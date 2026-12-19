Set-StrictMode -Version Latest
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot
$env:PYTHONPATH = Join-Path $projectRoot 'work\runtime_deps'
& python work\generate_music_ball_video.py @args
exit $LASTEXITCODE

