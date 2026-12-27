@echo off
setlocal
cd /d "%~dp0"

where cmake >nul 2>nul
if errorlevel 1 (
    echo [ERROR] cmake was not found in PATH.
    exit /b 1
)

if not exist "weights\Zuti-Gomoku1-easy-0.16m.gmk" (
    echo [ERROR] weights\Zuti-Gomoku1-easy-0.16m.gmk is missing.
    echo Run export_model.py first, for example:
    echo     python export_model.py --checkpoint gomoku_15x15_490.pt
    exit /b 1
)

echo === Building and testing x86 (maximum compatibility) ===
cmake --preset vs2022-x86 || exit /b 1
cmake --build --preset x86-release || exit /b 1
ctest --preset x86-release || exit /b 1

echo === Building and testing x64 ===
cmake --preset vs2022-x64 || exit /b 1
cmake --build --preset x64-release || exit /b 1
ctest --preset x64-release || exit /b 1

echo.
echo Build and tests finished successfully.
echo   x86: build\x86\bin\GomokuAI.exe
echo   x64: build\x64\bin\GomokuAI.exe
exit /b 0
