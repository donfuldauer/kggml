@echo off
rem Builds and installs the release kggml-diffusion native libraries for Windows arm64 (kggml_diffusion.dll +
rem kggml_diffusion_jni.dll; issue #155), linked dynamically against the arm64 runtime in build\native-windows-arm64.
rem
rem Usage (from the repository root, in cmd):
rem   kggml-runtime\native\scripts\build-windows-arm64.cmd <install-prefix>   (once, builds the runtime)
rem   kggml-diffusion\native\scripts\build-windows-arm64.cmd <install-prefix>
rem
rem Cross-compiled with LLVM clang for the MSVC ABI like the runtime (kggml-runtime\native\scripts\windows-arm64-env.cmd
rem lists the Visual Studio components it needs). No CTest: an x64 host cannot run the result;
rem scripts/ci/audit_pe_linkage.py checks its architecture and linkage instead.
setlocal EnableExtensions
set "PREFIX=%~1"
if "%PREFIX%"=="" (echo usage: %~nx0 ^<install-prefix^> & exit /b 2)
if not exist build\native-windows-arm64\kggml-runtime-config.cmake (
  echo build\native-windows-arm64 has no arm64 runtime: run kggml-runtime\native\scripts\build-windows-arm64.cmd first
  exit /b 1
)

call "%~dp0..\..\..\kggml-runtime\native\scripts\windows-arm64-env.cmd" || exit /b 1

rem Same clang as the runtime, by full path (see the runtime script).
cmake -S kggml-diffusion/native --preset windows-arm64 -B build/native-diffusion-windows-arm64 ^
  "-DCMAKE_C_COMPILER=%CLANG_DIR%clang.exe" "-DCMAKE_CXX_COMPILER=%CLANG_DIR%clang++.exe" || exit /b 1
cmake --build build/native-diffusion-windows-arm64 --config Release -j 4 || exit /b 1
cmake --install build/native-diffusion-windows-arm64 --config Release --prefix "%PREFIX%" || exit /b 1
echo Installed the windows-arm64 kggml-diffusion libraries to %PREFIX%
