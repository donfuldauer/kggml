@echo off
rem Builds and installs the release runtime for Windows arm64 (windows-aarch64 in the JVM jar; issue #91).
rem
rem Usage (from the repository root, in cmd): kggml-runtime\native\scripts\build-windows-arm64.cmd <install-prefix>
rem
rem Compiles with LLVM clang for the MSVC ABI (ggml's CPU backend rejects cl.exe for ARM); windows-arm64-env.cmd lists
rem the Visual Studio components it needs. On an x64 host the result cannot run there;
rem scripts/ci/check_native_arch.py checks it after staging. The engines' build-windows-arm64.cmd link against
rem build/native-windows-arm64 (issue #155).
setlocal EnableExtensions
set "PREFIX=%~1"
if "%PREFIX%"=="" (echo usage: %~nx0 ^<install-prefix^> & exit /b 2)

call "%~dp0windows-arm64-env.cmd" || exit /b 1

rem Pass the chosen clang by full path: a build directory configured earlier with another clang keeps that one in
rem its CMake cache otherwise. When the path differs, CMake discards the cache and configures again.
cmake -S kggml-runtime/native --preset windows-arm64 -B build/native-windows-arm64 ^
  "-DCMAKE_C_COMPILER=%CLANG_DIR%clang.exe" "-DCMAKE_CXX_COMPILER=%CLANG_DIR%clang++.exe" || exit /b 1
cmake --build build/native-windows-arm64 --config Release -j 4 || exit /b 1
cmake --install build/native-windows-arm64 --config Release --prefix "%PREFIX%" || exit /b 1
echo Installed the windows-arm64 runtime to %PREFIX%
