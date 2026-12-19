@echo off
cd /d "%~dp0"
taskkill /F /IM assetlens.exe >nul 2>&1
cargo build --release --manifest-path src-tauri\Cargo.toml
if errorlevel 1 (
    if /I not "%~1"=="nopause" pause
    exit /b 1
)
if defined CARGO_TARGET_DIR (
    set "REL_DIR=%CARGO_TARGET_DIR%\release"
) else if exist "src-tauri\target\release\assetlens.exe" (
    set "REL_DIR=src-tauri\target\release"
) else if exist ".cargo\config.toml" (
    for /f "tokens=1,* delims==" %%A in ('findstr /i "target-dir" ".cargo\config.toml"') do set "CFG_DIR=%%B"
)
if not defined CFG_DIR goto :after_cfg
set "CFG_DIR=%CFG_DIR: =%"
set "CFG_DIR=%CFG_DIR:"=%"
set "CFG_DIR=%CFG_DIR:/=\%"
set "REL_DIR=%CFG_DIR%\release"
:after_cfg
if not defined REL_DIR set "REL_DIR=src-tauri\target\release"
if not exist "builds\current-build" mkdir "builds\current-build"
if exist "builds\current-build\DirectML.dll" del /Q "builds\current-build\DirectML.dll" >nul
if exist "builds\current-build\onnxruntime*.dll" del /Q "builds\current-build\onnxruntime*.dll" >nul
copy /Y "%REL_DIR%\assetlens.exe" "builds\current-build\" >nul
if exist "%REL_DIR%\DirectML.dll" copy /Y "%REL_DIR%\DirectML.dll" "builds\current-build\" >nul
if exist "%REL_DIR%\onnxruntime_providers_shared.dll" copy /Y "%REL_DIR%\onnxruntime_providers_shared.dll" "builds\current-build\" >nul
if exist "%REL_DIR%\onnxruntime_providers_nv_tensorrt_rtx.dll" copy /Y "%REL_DIR%\onnxruntime_providers_nv_tensorrt_rtx.dll" "builds\current-build\" >nul
if exist "%REL_DIR%\tensorrt_rtx_1_4.dll" copy /Y "%REL_DIR%\tensorrt_rtx_1_4.dll" "builds\current-build\" >nul
if exist "%REL_DIR%\tensorrt_onnxparser_rtx_1_4.dll" copy /Y "%REL_DIR%\tensorrt_onnxparser_rtx_1_4.dll" "builds\current-build\" >nul
echo.
echo Final build ready: builds\current-build\assetlens.exe
if /I not "%~1"=="nopause" pause
