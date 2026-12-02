@echo off
rem Builds the JVM desktop GPU add-on for Windows x64 (issue #92): ggml's Vulkan backend as a loadable backend module
rem (ggml-vulkan.dll, linked against the same ggml as :kggml-runtime, whose ggml-base.dll it imports at run time), and
rem stages it for the :kggml-runtime-vulkan jar at
rem build\native-vulkan-jvm\kggml\native-addons\windows-x86_64\ggml-vulkan\ggml-vulkan.dll.
rem
rem Usage (from the repository root, in an MSVC x64 developer prompt, cmd):
rem   kggml-runtime-vulkan\native\scripts\build-windows-x64.cmd
rem
rem Needs the Vulkan SDK (loader import library vulkan-1.lib + glslc) in VULKAN_SDK:
rem scripts\ci\setup\windows.ps1 -Vulkan installs the pinned one. The Vulkan headers are the pinned submodules.
rem Then scripts/ci/audit-gpu-addon.sh vulkan --desktop windows-x86_64 checks the module (Git Bash).
setlocal EnableExtensions
if "%VULKAN_SDK%"=="" (echo VULKAN_SDK is not set: run scripts\ci\setup\windows.ps1 -Vulkan or install the Vulkan SDK & exit /b 1)
where cl.exe >nul 2>nul || (echo cl.exe not found: run this from an MSVC x64 developer prompt & exit /b 1)

cmake -S kggml-runtime-vulkan/native --preset windows-x64 || exit /b 1
cmake --build build/native-vulkan-windows-x64 --config Release -j 4 || exit /b 1

set "OUT=build\native-vulkan-jvm\kggml\native-addons\windows-x86_64\ggml-vulkan"
if exist "%OUT%" rmdir /s /q "%OUT%"
mkdir "%OUT%" || exit /b 1
copy /y build\native-vulkan-windows-x64\bin\ggml-vulkan.dll "%OUT%\ggml-vulkan.dll" >nul || exit /b 1
echo ggml-vulkan.dll staged under %OUT%
