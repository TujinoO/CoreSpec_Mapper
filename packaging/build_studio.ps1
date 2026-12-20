param([string]$Python = 'tools\studio-build\Scripts\python.exe', [string]$Tag = (Get-Date -Format 'yyyyMMdd_HHmmss'))
$ErrorActionPreference = 'Stop'
if ($Tag -notmatch '^[a-zA-Z0-9_.-]+$') { throw 'Invalid build tag' }
Push-Location (Split-Path $PSScriptRoot)
try {
    $env:PYTHONUTF8 = '1'
    $env:PYTHONPATH = 'src'
    $dest = "release\staging6_$Tag"
    $qa = "output\studio_qa\build_$Tag"
    if ((Test-Path $dest) -or (Test-Path $qa)) { throw 'Choose a new tag to keep prior builds.' }
    if (!(Test-Path 'tools\studio-model.onnx')) { throw 'Run packaging\convert_studio_model.py in the conversion environment before building.' }
    New-Item -ItemType Directory -Path $qa | Out-Null
    & $Python -m PyInstaller --distpath $dest --workpath $qa packaging/corespec_studio.spec
    if ($LASTEXITCODE -ne 0) { throw 'Packaging failed' }
    $product = "$dest\CoreSpecMapper"
    Copy-Item -LiteralPath 'src\corespec_mapper\studio\guide.md' -Destination "$product\使用指南.md"
    $proc = Start-Process -FilePath "$product\CoreSpecMapper.exe" -WindowStyle Hidden -ArgumentList @('--self-test', "$qa\selftest") -Wait -PassThru
    if ($proc.ExitCode -ne 0 -or !(Test-Path "$qa\selftest\passed.json")) { throw "Packaged self-test failed. Check $qa\selftest" }
    Get-Content -LiteralPath "$qa\selftest\passed.json" -Encoding UTF8
} finally { Pop-Location }
