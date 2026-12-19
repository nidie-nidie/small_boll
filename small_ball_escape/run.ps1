Set-StrictMode -Version Latest
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot
$env:PYTHONPATH = Join-Path $projectRoot 'work\runtime_deps'
& python work\ring_escape_video\generate_sample.py @args
exit $LASTEXITCODE

