@echo off
rem Sets up the Windows arm64 cross toolchain in the CALLER's environment (no setlocal here): an MSVC arm64
rem developer environment (vcvarsall amd64_arm64, or arm64 on an arm64 host) plus LLVM clang, and sets CLANG_DIR
rem to the directory of the clang.exe chosen. Shared by the runtime's and the engines' build-windows-arm64.cmd
rem (issues #91, #155); call it from a script that has its own setlocal:  call ...\windows-arm64-env.cmd || exit /b 1
rem
rem ggml's CPU backend rejects cl.exe for ARM, so everything compiles with LLVM clang for the MSVC ABI and links with
rem the MSVC arm64 libraries. Needs Visual Studio 2022 or later (or Build Tools) with the MSVC ARM64 build tools and
rem the "C++ Clang tools for Windows" component. Visual Studio's own clang is preferred: its STL headers check the
rem clang version (STL1000), so a standalone LLVM (C:\Program Files\LLVM, also on GitHub's Windows images) that is
rem older than the Visual Studio release fails to compile. A standalone LLVM is used only when Visual Studio has none.

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (echo vswhere.exe not found: install Visual Studio 2022 or its Build Tools & exit /b 1)
set "VSINSTALL="
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.ARM64 -property installationPath`) do set "VSINSTALL=%%i"
if "%VSINSTALL%"=="" (echo No Visual Studio with the MSVC ARM64 build tools ^(Microsoft.VisualStudio.Component.VC.Tools.ARM64^) & exit /b 1)

rem Start from a clean MSVC environment: a job may already have an x64 one (LIB / INCLUDE / LIBPATH).
set "LIB=" & set "INCLUDE=" & set "LIBPATH=" & set "VSCMD_ARG_TGT_ARCH=" & set "VSCMD_ARG_HOST_ARCH="
set "VCVARS_ARCH=amd64_arm64"
if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" set "VCVARS_ARCH=arm64"
call "%VSINSTALL%\VC\Auxiliary\Build\vcvarsall.bat" %VCVARS_ARCH% >nul || (echo vcvarsall %VCVARS_ARCH% failed & exit /b 1)

if exist "%VSINSTALL%\VC\Tools\Llvm\x64\bin\clang.exe" set "PATH=%VSINSTALL%\VC\Tools\Llvm\x64\bin;%PATH%"
where clang >nul 2>&1 || if exist "%ProgramFiles%\LLVM\bin\clang.exe" set "PATH=%ProgramFiles%\LLVM\bin;%PATH%"
where clang >nul 2>&1 || (echo clang not found: install LLVM or the Visual Studio "C++ Clang tools for Windows" component & exit /b 1)
set "CLANG_EXE="
for /f "delims=" %%c in ('where clang') do if not defined CLANG_EXE set "CLANG_EXE=%%c"
for %%d in ("%CLANG_EXE%") do set "CLANG_DIR=%%~dpd"
echo clang: %CLANG_EXE%
"%CLANG_EXE%" --version | findstr /i "version"
where ninja >nul 2>&1 || (echo ninja not found & exit /b 1)
exit /b 0
