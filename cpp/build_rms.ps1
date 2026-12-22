param([string]$Compiler = "$PSScriptRoot/../build/llvm-mingw-20240619-ucrt-x86_64/bin/clang++.exe")
$ErrorActionPreference = "Stop"
$build = "$PSScriptRoot/../build"
New-Item -ItemType Directory -Force $build | Out-Null
& $Compiler -std=c++17 -O3 -shared "$PSScriptRoot/rms.cpp" -o "$build/inferx_rms.dll"
if ($LASTEXITCODE) { throw "RMSNorm build failed" }
