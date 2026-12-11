<#
.SYNOPSIS
  Installs what CI needs on a Windows machine (the hosted windows-* runner, or a contributor's PC), only when
  missing. Idempotent; a no-op on a prepared machine.

.DESCRIPTION
  - Visual Studio 2022 (or its Build Tools) must exist; its C++ x64 tools are required.
  - -Arm64 also requires the MSVC ARM64 build tools and the C++ Clang tools (ggml rejects cl.exe for ARM; issue #91),
    and adds them with the Visual Studio Installer when missing.
  - Ninja is installed with winget (or Chocolatey) when missing.
  - -Vulkan provides the Vulkan SDK (loader import library vulkan-1.lib + glslc) that the desktop Vulkan add-on
    (kggml-runtime-vulkan, issue #92) builds with: an existing SDK in VULKAN_SDK is used as is; otherwise the pinned
    LunarG SDK below is downloaded, checked against its SHA-256 and installed to C:\VulkanSDK\<version>. VULKAN_SDK is
    exported to later GitHub Actions steps (GITHUB_ENV); on a contributor's PC set it in the shell that builds.
  - On GitHub Actions (GITHUB_ACTIONS=true) Gradle is pointed at Maven Central mirrors: Maven Central answers the
    hosted runners' shared egress IPs with HTTP 429, so scripts/gradle/maven-central-mirror.init.gradle.kts is copied
    into the Gradle user home's init.d, as scripts/install-gradle-mirror.sh does on Linux and macOS
    (KGGML_GRADLE_MIRROR=1 forces it, KGGML_GRADLE_MIRROR=0 skips it).

  Installing Visual Studio components needs administrator rights. The script runs the installer directly when it is
  already elevated (as on hosted runners); otherwise it asks Windows to elevate through the UAC prompt, and if that
  is not possible it fails and prints the one-time command to run in an elevated prompt.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts/ci/setup/windows.ps1 -Arm64
.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts/ci/setup/windows.ps1 -Vulkan
#>
param([switch]$Arm64, [switch]$Vulkan)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Test-Admin {
    $principal = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

$identity = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$elevated = Test-Admin
Write-Host "runner setup (windows): running as $identity (administrator: $elevated)"

# ---- Maven Central mirrors for Gradle (scripts/install-gradle-mirror.sh) ------------------------------------------
if ($env:KGGML_GRADLE_MIRROR -eq '1' -or ($env:KGGML_GRADLE_MIRROR -ne '0' -and $env:GITHUB_ACTIONS -eq 'true')) {
    $mirrorSrc = Join-Path $PSScriptRoot '..\..\gradle\maven-central-mirror.init.gradle.kts'
    $gradleHome = if ($env:GRADLE_USER_HOME) { $env:GRADLE_USER_HOME } else { Join-Path $HOME '.gradle' }
    $initDir = Join-Path $gradleHome 'init.d'
    New-Item -ItemType Directory -Force -Path $initDir | Out-Null
    Copy-Item -Path $mirrorSrc -Destination (Join-Path $initDir 'maven-central-mirror.init.gradle.kts') -Force
    Write-Host "runner setup (windows): Maven Central mirror init script installed ($initDir)"
}

# ---- Visual Studio ----------------------------------------------------------------------------------------------
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path $vswhere)) { throw 'Visual Studio 2022 (or Build Tools) is not installed: vswhere.exe is missing' }
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) { throw 'No Visual Studio with the C++ x64 build tools (Microsoft.VisualStudio.Component.VC.Tools.x86.x64)' }
$vsPath = @($vsPath)[0]

$components = @()
if ($Arm64) {
    $components += 'Microsoft.VisualStudio.Component.VC.Tools.ARM64'   # MSVC ARM64 libraries (CRT, STL, link)
    $components += 'Microsoft.VisualStudio.Component.VC.Llvm.Clang'     # clang, which ggml needs for ARM
}
# `vswhere -path` ignores -requires, so ask which instances have the component and compare the path.
function Test-Component([string]$id) {
    $paths = @(& $vswhere -products * -requires $id -property installationPath)
    return $paths -contains $vsPath
}
$missing = @($components | Where-Object { -not (Test-Component $_) })

if ($missing.Count -gt 0) {
    $installer = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vs_installer.exe'
    $vsArgs = @('modify', '--installPath', "`"$vsPath`"") + ($missing | ForEach-Object { @('--add', $_) }) +
        @('--quiet', '--norestart')
    $manual = "`"$installer`" $($vsArgs -join ' ')"
    Write-Host "runner setup (windows): adding $($missing -join ', ') to $vsPath"
    try {
        if ($elevated) {
            $proc = Start-Process -FilePath $installer -ArgumentList $vsArgs -Wait -PassThru -NoNewWindow
        } else {
            $proc = Start-Process -FilePath $installer -ArgumentList $vsArgs -Wait -PassThru -Verb RunAs
        }
    } catch {
        Write-Host "::error::Installing Visual Studio components needs administrator rights, and $identity cannot elevate."
        Write-Host "Run once in an elevated prompt on this machine:"
        Write-Host "  $manual"
        exit 1
    }
    # 3010: success, reboot required (the new components are usable without one).
    if ($proc.ExitCode -ne 0 -and $proc.ExitCode -ne 3010) {
        throw "vs_installer exited with $($proc.ExitCode) (is Visual Studio or its installer running?). Command: $manual"
    }
    $still = @($components | Where-Object { -not (Test-Component $_) })
    if ($still.Count -gt 0) { throw "Components still missing after the installer ran: $($still -join ', ')" }
}

# ---- Ninja -------------------------------------------------------------------------------------------------------
if (-not (Get-Command ninja -ErrorAction SilentlyContinue)) {
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        winget install --id Ninja-build.Ninja --exact --silent --accept-package-agreements --accept-source-agreements
    } elseif (Get-Command choco -ErrorAction SilentlyContinue) {
        choco install ninja -y --no-progress
    } else {
        throw 'Ninja is missing and neither winget nor Chocolatey is available'
    }
    if ($LASTEXITCODE -ne 0) { throw "Installing Ninja failed ($LASTEXITCODE)" }
    # winget puts its command shims in a per-user Links directory; make later steps of this job see them.
    $links = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links'
    if ($env:GITHUB_PATH -and (Test-Path $links)) { Add-Content -Path $env:GITHUB_PATH -Value $links }
}

# ---- Vulkan SDK (-Vulkan) ----------------------------------------------------------------------------------------
# Pinned LunarG Vulkan SDK (https://vulkan.lunarg.com/sdk/home#windows). Only its loader import library and glslc are
# used: the headers are the pinned Khronos submodules, and nothing from the SDK is shipped.
$VulkanSdkVersion = '1.4.363.1'
$VulkanSdkSha256 = 'c02932bd9a968b22d404536108adaacac908c081cd6b0113f5bfefc523dd0a6a'
function Test-VulkanSdk([string]$root) {
    return $root -and (Test-Path (Join-Path $root 'Lib\vulkan-1.lib')) -and (Test-Path (Join-Path $root 'Bin\glslc.exe'))
}
if ($Vulkan) {
    $sdk = $env:VULKAN_SDK
    if (-not (Test-VulkanSdk $sdk)) {
        $sdk = "C:\VulkanSDK\$VulkanSdkVersion"
        if (-not (Test-VulkanSdk $sdk)) {
            if (-not $elevated) {
                throw "Installing the Vulkan SDK needs administrator rights; run this script elevated once, or install " +
                    "the Vulkan SDK $VulkanSdkVersion from https://vulkan.lunarg.com and set VULKAN_SDK"
            }
            $exe = Join-Path ([IO.Path]::GetTempPath()) "vulkansdk-windows-X64-$VulkanSdkVersion.exe"
            $url = "https://sdk.lunarg.com/sdk/download/$VulkanSdkVersion/windows/vulkansdk-windows-X64-$VulkanSdkVersion.exe"
            Write-Host "runner setup (windows): downloading the Vulkan SDK $VulkanSdkVersion"
            $ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is very slow with its progress bar
            Invoke-WebRequest -Uri $url -OutFile $exe -UseBasicParsing
            $actual = (Get-FileHash -Algorithm SHA256 $exe).Hash.ToLowerInvariant()
            if ($actual -ne $VulkanSdkSha256) {
                Remove-Item $exe -Force
                throw "Vulkan SDK installer SHA-256 mismatch: expected $VulkanSdkSha256, got $actual"
            }
            $proc = Start-Process -FilePath $exe -Wait -PassThru -NoNewWindow -ArgumentList @(
                '--root', $sdk, '--accept-licenses', '--default-answer', '--confirm-command', 'install')
            Remove-Item $exe -Force
            if ($proc.ExitCode -ne 0) { throw "The Vulkan SDK installer exited with $($proc.ExitCode)" }
            if (-not (Test-VulkanSdk $sdk)) { throw "The Vulkan SDK at $sdk lacks Lib\vulkan-1.lib or Bin\glslc.exe" }
        }
    }
    $env:VULKAN_SDK = $sdk
    if ($env:GITHUB_ENV) { Add-Content -Path $env:GITHUB_ENV -Value "VULKAN_SDK=$sdk" }
    Write-Host "runner setup (windows): Vulkan SDK at $sdk"
}

Write-Host "runner setup (windows): Visual Studio at $vsPath; components OK: $(if ($components) { $components -join ', ' } else { 'C++ x64' })"
