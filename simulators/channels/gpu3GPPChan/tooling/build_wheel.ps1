# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ==============================================================================
# gpu3gppchan Windows wheel builder.
#
# Counterpart to tooling/build_wheel.sh (Linux). Provisions the entire CUDA
# toolchain from PyPI via uv; the only system prerequisite is Visual Studio
# Build Tools 2022 (for cl.exe, lib.exe and dumpbin.exe).
# CMake downloads a pinned MathDx SDK and compiles its headers without edits.
#
# Prerequisites:
#   - Visual Studio Build Tools 2022, "Desktop development with C++" workload
#     (provides cl.exe, lib.exe, dumpbin.exe and vcvars64.bat).
#   - uv on PATH (https://docs.astral.sh/uv/). uv fetches the interpreter and
#     resolves the whole build environment, including nvcc, from PyPI.
#   - git on PATH (CMake FetchContent builds HDF5 and yaml-cpp from source).
#   - No CUDA Toolkit install is required.
#   The resulting wheel links the MSVC runtime dynamically (/MD), as every
#   CPython extension must, so the target machine needs the Microsoft Visual
#   C++ Redistributable. Two distinct pieces are involved:
#     - VCRUNTIME140.dll (+ the UCRT, part of Windows 10+) -- the C runtime.
#       A working CPython implies these, since CPython links them itself.
#     - MSVCP140.dll -- the C++ standard library. CPython is written in C and
#       does NOT pull this in, so a working Python install does not imply it.
#       This wheel needs it because gpu3gppchan, yaml-cpp and nanobind are C++.
#       NOT HDF5: WindowsDeps.cmake:24 sets HDF5_BUILD_CPP_LIB OFF, so only
#       HDF5's C library is built and it contributes no MSVCP140 dependency.
#   In practice MSVCP140.dll is present on any machine with the Build Tools
#   installed, and on most others via unrelated applications, so this rarely
#   bites -- but it is not guaranteed by Python alone.
#
# Usage:
#   pwsh tooling/build_wheel.ps1 [-CudaArchs "89"] [-Clean]
#   pwsh tooling/build_wheel.ps1 -PythonVersions 3.12,3.14t
#   pwsh tooling/build_wheel.ps1 -PythonVersions 3.12 -NoAbi3   # version-specific
#   .\tooling\build_wheel.ps1 --gpu 6  # also accepts -Gpu 6
#
# Like build_wheel.sh, the requested versions are partitioned: every
# non-free-threaded >= 3.12 collapses into ONE stable-ABI (abi3) wheel built
# with the lowest of them, and everything else (< 3.12, and every free-threaded
# build, which cannot use the stable ABI) gets its own version-specific wheel.
# So the default list (3.12, 3.14t) yields a cp312-abi3 wheel and a
# cp314-cp314t wheel. The free-threaded wheel is installable because
# cupy-cuda13x >= 14.2.0 publishes cp314t wheels for Windows (win_amd64 and
# win_arm64), matching the cupy floor in setup.py.
# ==============================================================================

[CmdletBinding(PositionalBinding = $false)]
param(
    [string]   $CudaArchs = $env:GPU3GPPCHAN_CUDA_ARCHS,
    [string[]] $PythonVersions = @("3.12", "3.14t"),
    [string]   $OutDir = "dist",
    [switch]   $Clean,
    [switch]   $NoSmoke,
    [switch]   $NoAbi3,
    [Alias('-gpu')][string] $Gpu,
    [Parameter(ValueFromRemainingArguments = $true)][string[]] $ExtraArgs
)

$ErrorActionPreference = "Stop"
# PowerShell's interactive parser treats --gpu as an ordinary argument;
# -File accepts it through the alias. Handle both invocation forms.
for ($i = 0; $i -lt $ExtraArgs.Count; $i++) {
    if ($ExtraArgs[$i] -ne '--gpu' -or $i + 1 -ge $ExtraArgs.Count) {
        throw "Unexpected argument '$($ExtraArgs[$i])'; expected --gpu INDEX|UUID|all"
    }
    $Gpu = $ExtraArgs[++$i]
}
if ($PSBoundParameters.ContainsKey('Gpu') -or $ExtraArgs.Count -gt 0) {
    if ($Gpu -notmatch '^(all|[0-9]+|GPU-[0-9a-fA-F-]+)$') {
        throw '-Gpu / --gpu must be a single GPU index, GPU UUID, or all'
    }
}
if (-not $CudaArchs) { $CudaArchs = "80;86;89;90;100;120;121" }

$RepoRoot = Split-Path -Parent $PSScriptRoot
$OutPath  = Join-Path $RepoRoot $OutDir

function Write-Log([string] $Message) { Write-Host "[gpu3gppchan] $Message" -ForegroundColor Green }

function Assert-SafeCleanPath([string] $Path) {
    $fullPath = [System.IO.Path]::GetFullPath($Path)
    $rootPath = [System.IO.Path]::GetPathRoot($fullPath)
    $repoPath = [System.IO.Path]::GetFullPath($RepoRoot)
    if ($fullPath -eq $rootPath -or $fullPath -eq $repoPath) {
        throw "Refusing to clean unsafe directory: $fullPath"
    }
}

# $ErrorActionPreference = "Stop" does NOT trap a non-zero exit from a native
# executable: that only happens when $PSNativeCommandUseErrorActionPreference
# is $true, which is off by default (pwsh 7.6, Windows PowerShell 5.1). Every
# external invocation below is therefore checked explicitly through this helper
# -- without it a failed `uv venv` or `uv pip install` would sail past and the
# script would report "Smoke test passed" for a wheel it never installed.
function Assert-ExitCode([string] $What) {
    if ($LASTEXITCODE -ne 0) { throw "$What failed with exit code $LASTEXITCODE" }
}

# Accept both invocation styles. `& ./build_wheel.ps1 -PythonVersions 3.10,3.11`
# binds a real array, but `pwsh -File ./build_wheel.ps1 -PythonVersions 3.10,3.11`
# -- the form this script's own usage documents -- does NOT parse array syntax
# and hands over the single string "3.10,3.11". Splitting on commas and
# whitespace makes both work, and also accepts the "3.10 3.11" spelling that
# build_wheel.sh's --python-versions takes.
$PythonVersions = @(
    $PythonVersions |
        ForEach-Object { $_ -split '[,\s]+' } |
        Where-Object { $_ }
)

# Parse a requested version into its parts. Only the first two components form
# the wheel tag, because uv accepts a full patch version too: "3.12.12" is a
# legitimate --python argument, and naively stripping the dots would yield
# "cp31212" and fail the tag match at the very end of an otherwise successful
# build. Anything unrecognisable is rejected here, before any building starts.
function ConvertTo-PythonVersionInfo([string] $Version) {
    if ($Version -notmatch '^(\d+)\.(\d+)(?:\.\d+)*(t?)$') {
        throw "-PythonVersions entries must be CPython versions such as 3.12, 3.12.12 or 3.13t (got '$Version')"
    }
    [pscustomobject]@{
        Raw          = $Version
        Major        = [int] $Matches[1]
        Minor        = [int] $Matches[2]
        FreeThreaded = ($Matches[3] -eq 't')
    }
}

# Partition into build specs, mirroring build_wheel.sh. The stable ABI is only
# valid on a non-free-threaded CPython >= 3.12, so free-threaded builds and
# anything older always get their own version-specific wheel.
$parsed = @($PythonVersions | ForEach-Object { ConvertTo-PythonVersionInfo $_ })
$abi3Group  = @($parsed | Where-Object { -not $NoAbi3 -and -not $_.FreeThreaded -and $_.Major -eq 3 -and $_.Minor -ge 12 })
$versioned  = @($parsed | Where-Object { $_ -notin $abi3Group })

$specs = @()
if ($abi3Group.Count -gt 0) {
    # Build with the lowest member: an abi3 wheel tagged cpXY is installable on
    # that version and every later non-free-threaded 3.x, so one wheel covers
    # the whole group.
    $lowest = @($abi3Group | Sort-Object Minor)[0]
    $tag = "cp$($lowest.Major)$($lowest.Minor)"
    $specs += [pscustomobject]@{
        BuildVersion = $lowest.Raw
        PyTag        = $tag
        AbiTag       = "abi3"
        LimitedApi   = $tag
        SmokeVersions = @($abi3Group | ForEach-Object { $_.Raw })
    }
}
foreach ($p in $versioned) {
    $tag = "cp$($p.Major)$($p.Minor)"
    $specs += [pscustomobject]@{
        BuildVersion = $p.Raw
        PyTag        = $tag
        AbiTag       = if ($p.FreeThreaded) { "${tag}t" } else { $tag }
        LimitedApi   = $null
        SmokeVersions = @($p.Raw)
    }
}
if ($specs.Count -eq 0) { throw "-PythonVersions produced no build specs" }

# -- Locate MSVC -------------------------------------------------------------
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    throw "vswhere.exe not found. Install Visual Studio Build Tools 2022 with the C++ workload."
}
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
Assert-ExitCode "vswhere.exe"
if (-not $vsPath) { throw "No Visual Studio C++ toolset found. Install the 'Desktop development with C++' workload." }
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found at $vcvars" }
Write-Log "MSVC: $vsPath"

if ($Clean -and (Test-Path $OutPath)) {
    # No -ErrorAction SilentlyContinue: if the output directory cannot be
    # cleared (AV or an open handle on a wheel), that must be loud. Swallowing
    # it would leave a stale wheel behind for the pattern match below to find.
    Assert-SafeCleanPath $OutPath
    Write-Log "Cleaning $OutPath"
    Remove-Item $OutPath -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $OutPath | Out-Null

# NOTE: python/build is deliberately NOT deleted here. Repeat builds used to
# fail because the CMake cache under it pinned CMAKE_CUDA_COMPILER into the
# frontend's isolated build environment, which is deleted after every build.
# That is now fixed at the source, by the `--fresh` configure in setup.py, and
# fixed there rather than here on purpose: a plain `uv build python/` or
# `pip install ./python` hits exactly the same staleness and never runs this
# script, so a fix confined to this file would leave that path broken.

Write-Log "CUDA architectures : $CudaArchs"
Write-Log "Wheels to build    : $(($specs | ForEach-Object { "$($_.PyTag)-$($_.AbiTag)" }) -join ', ')"

# -- Build -------------------------------------------------------------------
# uv resolves the build backend's requires (including cuda-toolkit) into an
# isolated build env, so nvcc is provisioned automatically.
#
# --python is mandatory, not cosmetic: without it uv picks its own default
# interpreter for the isolated build env (currently 3.14), and the wheel comes
# out tagged for that version instead of the one asked for.
#
# NOTE: %PATH% must not be referenced in this command string -- cmd expands it
# before vcvars64.bat runs, which would wipe cl.exe from PATH.
#
# Both environment variables are saved and restored around the build. Unlike
# build_wheel.sh, which can `export` freely because the shell process exits,
# this script may be dot-sourced or invoked as `& ./tooling/build_wheel.ps1`
# from an interactive session, where a leaked GPU3GPPCHAN_CUDA_ARCHS would
# silently become the default for every later run (the -CudaArchs default
# reads that same variable).
#
# GPU3GPPCHAN_LIMITED_API is set per spec rather than inherited: setup.py turns
# it into a stable-ABI (abi3) build, so it must be set for the abi3 spec and
# cleared for every version-specific one. Leaving a caller's value in place
# would silently turn a requested cp310 wheel into an abi3 one (or fail, since
# setup.py rejects the stable ABI below 3.12 and on free-threaded builds).
# build_wheel.sh unsets it around every version-specific build for the same
# reason.
$prevCudaArchs  = $env:GPU3GPPCHAN_CUDA_ARCHS
$prevLimitedApi = $env:GPU3GPPCHAN_LIMITED_API
$prevVisibleDevices = $env:CUDA_VISIBLE_DEVICES
$prevDeviceOrder = $env:CUDA_DEVICE_ORDER
$built = @()
try {
    if ($PSBoundParameters.ContainsKey('Gpu') -or $ExtraArgs.Count -gt 0) {
        if ($Gpu -eq 'all') { Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue }
        else { $env:CUDA_VISIBLE_DEVICES = $Gpu }
    }
    if (-not $env:CUDA_DEVICE_ORDER) { $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID' }
    $env:GPU3GPPCHAN_CUDA_ARCHS = $CudaArchs

    foreach ($spec in $specs) {
        Write-Log "-- Building $($spec.PyTag)-$($spec.AbiTag) (interpreter $($spec.BuildVersion)) --"
        $env:GPU3GPPCHAN_LIMITED_API = $spec.LimitedApi

        # Redirect uv's stderr through cmd's stdout.  Otherwise PowerShell
        # treats ordinary build-progress output on stderr as a terminating
        # NativeCommandError under this script's Stop error policy.
        $buildCmd = "call `"$vcvars`" && uv build --python $($spec.BuildVersion) --wheel --out-dir `"$OutPath`" `"$RepoRoot\python`" 2>&1"
        & cmd.exe /c $buildCmd
        Assert-ExitCode "Wheel build ($($spec.PyTag)-$($spec.AbiTag))"

        # Match on the full expected tag, not just "*win_amd64.whl": an abi3 or
        # wrong-interpreter wheel must fail here rather than be reported as a
        # success.
        $wheelPattern = "gpu3gppchan-*-$($spec.PyTag)-$($spec.AbiTag)-win_amd64.whl"
        $wheel = Get-ChildItem $OutPath -Filter "*.whl" |
                 Where-Object { $_.Name -like $wheelPattern } |
                 Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if (-not $wheel) {
            $found = (Get-ChildItem $OutPath -Filter "*.whl" | ForEach-Object { $_.Name }) -join ", "
            if (-not $found) { $found = "(none)" }
            throw "No wheel matching '$wheelPattern' in ${OutPath}. Found: $found"
        }
        Write-Log "Built: $($wheel.Name)"
        $built += [pscustomobject]@{ Spec = $spec; Wheel = $wheel }
    }
    # Build-only flags are restored before smoke tests; GPU selection stays
    # active until the full-build finally block restores the caller's values.
    $env:GPU3GPPCHAN_CUDA_ARCHS  = $prevCudaArchs
    $env:GPU3GPPCHAN_LIMITED_API = $prevLimitedApi

    # setup.py bundles the source-built, thread-safe gpu3gppchan_hdf5.dll beside
    # the extension. The package registers its directory before importing the .pyd.
    # gpu3gppchan and yaml-cpp remain static. CUDA DLLs come from the declared pip
    # dependencies; OS and Visual C++ runtime DLLs are not bundled.

    # -- Smoke test in a clean venv ----------------------------------------------
    # An abi3 wheel is smoke-tested on EVERY version it claims to cover, not just
    # the one it was built with -- that claim is the whole point of the stable ABI
    # and is exactly what would break silently if nanobind fell back to a
    # version-specific build.
    if (-not $NoSmoke) {
        foreach ($entry in $built) {
            foreach ($ver in $entry.Spec.SmokeVersions) {
                $smokeVenv = Join-Path $env:TEMP "gpu3gppchan-smoke-$ver"
                if (Test-Path $smokeVenv) {
                    # Deliberately not silenced: if a stale venv survives (a held
                    # handle on python.exe, say), `uv venv` fails too, and its
                    # python.exe -- still carrying the *previous* wheel -- would
                    # otherwise run the smoke test and pass, certifying a wheel
                    # that was never installed.
                    Remove-Item $smokeVenv -Recurse -Force
                }
                Write-Log "Smoke-testing $($entry.Wheel.Name) on Python $ver"
                & uv venv --python $ver $smokeVenv
                Assert-ExitCode "uv venv ($ver)"
                $smokePy = Join-Path $smokeVenv "Scripts\python.exe"
                if (-not (Test-Path $smokePy)) { throw "uv venv did not produce $smokePy" }
                & uv pip install --python $smokePy --quiet $entry.Wheel.FullName
                Assert-ExitCode "uv pip install $($entry.Wheel.Name) ($ver)"
                & $smokePy (Join-Path $RepoRoot "tooling\use_python_wheel.py")
                Assert-ExitCode "Smoke test ($($entry.Wheel.Name) on $ver)"
            }
        }
        Write-Log "Smoke tests passed"
    }

    Write-Log "Done. $($built.Count) wheel(s) in ${OutPath}:"
    foreach ($entry in $built) { Write-Log "  $($entry.Wheel.Name)" }
}
finally {
    $env:GPU3GPPCHAN_CUDA_ARCHS  = $prevCudaArchs
    $env:GPU3GPPCHAN_LIMITED_API = $prevLimitedApi
    $env:CUDA_VISIBLE_DEVICES   = $prevVisibleDevices
    $env:CUDA_DEVICE_ORDER      = $prevDeviceOrder
}
