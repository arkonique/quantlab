# Provision a private CPython runtime without changing the machine's Python or PATH.
$ErrorActionPreference = 'Stop'
$arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
switch ($arch) {
    'AMD64' {
        $target = 'x86_64-pc-windows-msvc'
        $digest = '8eeb270d51cc9cd544cb6c314719f170b251859b61016ec7915494d016ef5932'
    }
    'ARM64' {
        $target = 'aarch64-pc-windows-msvc'
        $digest = '5c4f730b340221d5513ca9f6490d85e987b7ea295287534bd03a5b4712e0b6db'
    }
    default { throw "Unsupported architecture $arch. Run install.py with Python 3.11+." }
}
$base = Join-Path $env:LOCALAPPDATA 'QuantLab1\runtime'
$dest = Join-Path $base '3.13.18'
$stage = Join-Path $base ([guid]::NewGuid().ToString())
$archive = Join-Path $stage 'runtime.tar.gz'
$url = "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.13.18%2B20261215-$target-install_only_stripped.tar.gz"
New-Item -ItemType Directory -Force -Path $stage | Out-Null
try {
    Write-Host "Downloading private Python 3.13.18 for $target"
    $ProgressPreference = 'SilentlyContinue'
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $archive
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $digest) {
        throw 'Python download failed integrity verification.'
    }
    & "$env:SystemRoot\System32\tar.exe" -xzf $archive -C $stage
    if ($LASTEXITCODE -ne 0) { throw 'Could not extract Python.' }
    & (Join-Path $stage 'python\python.exe') -I -B -c "import venv,ensurepip,ssl"
    if ($LASTEXITCODE -ne 0) { throw 'The private Python runtime failed its startup check.' }
    Remove-Item -LiteralPath $archive
    if (Test-Path -LiteralPath $dest) { throw "Check existing runtime at $dest" }
    [IO.Directory]::Move($stage,$dest)
} finally {
    $expected = [IO.Path]::GetFullPath($base)
    if ((Test-Path -LiteralPath $stage) -and
        ([IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($stage)) -eq $expected) -and
        ((Split-Path $stage -Leaf) -match '^[a-f0-9-]{36}$')) {
        Remove-Item -LiteralPath $stage -Force -Recurse
    }
}
