# Build gpuchem.dll and its import library gpuchem.lib with nvcc and MSVC (Visual Studio 2022
# Build Tools, CUDA 12). The DLL links the C and CUDA runtimes statically: it needs only the
# NVIDIA driver. Usage: .\build.ps1 [-Arch 89] [-Out <folder>]
param([string]$Arch = "89", [string]$Out = $PSScriptRoot)
$ErrorActionPreference = "Stop"
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "No Visual Studio C++ build tools found" }
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
# vcvars64.bat runs vswhere.exe from PATH, where the installer does not put it
$env:PATH = "$(Split-Path $vswhere);$env:PATH"
if (-not $env:CUDA_PATH) { throw "CUDA_PATH is not set (install the CUDA 12 toolkit)" }
# CUDA_PATH is the toolkit's folder; some set-ups point it at its bin
$nvcc = @("bin\nvcc.exe", "nvcc.exe") | ForEach-Object { Join-Path $env:CUDA_PATH $_ } |
    Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $nvcc) { throw "No nvcc.exe under CUDA_PATH ($env:CUDA_PATH)" }
New-Item -ItemType Directory -Force $Out | Out-Null
$src = Join-Path $PSScriptRoot "gpuchem.cu"
$dll = Join-Path $Out "gpuchem.dll"
# sm_$Arch code plus PTX, so newer GPUs compile it at load
$cmd = "`"$vcvars`" >nul && `"$nvcc`" -O3 -shared -o `"$dll`" `"$src`" " +
       "-gencode arch=compute_$Arch,code=sm_$Arch -gencode arch=compute_$Arch,code=compute_$Arch " +
       "-Xcompiler `"/MT /O2`""
# stderr joined inside cmd: in Windows PowerShell any native stderr line stops the script here
cmd /c "$cmd 2>&1"
if ($LASTEXITCODE -ne 0) { throw "nvcc failed" }
Copy-Item (Join-Path $PSScriptRoot "gpuchem.h") $Out -ErrorAction SilentlyContinue
Get-ChildItem (Join-Path $Out "gpuchem.*") | Select-Object Name, Length
