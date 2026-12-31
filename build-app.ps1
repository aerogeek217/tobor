# Builds Tobor as one file to pass on: target\app\Tobor.exe. It needs nothing
# else, runs on 64-bit Windows PCs from about 2011 on (x86-64-v2: SSE4.2 and
# POPCNT) and opens in a window of its own.
#
#   powershell -ExecutionPolicy Bypass -File build-app.ps1
#
# With -Processor x86-64-v3 a training takes about a quarter less time, but the
# program crashes on PCs without AVX2 (before about 2013, and cheap ones for
# longer). tobor.bat builds for the PC it runs on instead and is not affected.
param([string]$Processor = 'x86-64-v2')

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Test-Step([string]$What) {
    if ($LASTEXITCODE -ne 0) { throw "$What failed." }
}

npm --prefix web install --no-audit --no-fund
Test-Step 'Installing the packages of the page'
# Whoever gets the file gets the licences of what is in it, or it isn't built.
$env:LICENCES_REQUIRED = '1'
try {
    npm --prefix web run build
    Test-Step 'Building the page'
} finally {
    $env:LICENCES_REQUIRED = $null
}

# These replace the flags in .cargo/config.toml. The Microsoft runtime goes
# into the file, and the paths of this PC, with its user name, stay out.
$cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
$flags = @(
    '-C', "target-cpu=$Processor",
    '-C', 'target-feature=+crt-static',
    '-C', 'link-arg=/PDBALTPATH:Tobor.pdb',
    "--remap-path-prefix=$env:USERPROFILE=~",
    "--remap-path-prefix=$cargoHome=cargo",
    "--remap-path-prefix=$PSScriptRoot=tobor"
)
$before = $env:CARGO_ENCODED_RUSTFLAGS
$env:CARGO_ENCODED_RUSTFLAGS = $flags -join [char]0x1f
try {
    cargo build --release -p tobor-app --target x86_64-pc-windows-msvc --target-dir target\app-build
    Test-Step 'Building the program'
} finally {
    $env:CARGO_ENCODED_RUSTFLAGS = $before
}

New-Item -ItemType Directory -Force target\app | Out-Null
$exe = 'target\app\Tobor.exe'
Copy-Item target\app-build\x86_64-pc-windows-msvc\release\Tobor.exe $exe -Force

# The user name must not leave this PC inside the file.
$text = [Text.Encoding]::GetEncoding(28591).GetString([IO.File]::ReadAllBytes((Resolve-Path $exe)))
if ($text.IndexOf("\$env:USERNAME\", [StringComparison]::OrdinalIgnoreCase) -ge 0) {
    Remove-Item $exe
    throw 'The program contains a path with your user name, so it was not kept.'
}
'{0}: {1:n1} MB' -f (Resolve-Path $exe), ((Get-Item $exe).Length / 1MB)
