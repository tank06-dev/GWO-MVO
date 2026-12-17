@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ==================================================
echo   GWO / MVO - Phong thi nghiem toi uu hoa
echo ==================================================

if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
    goto :run_app
)

echo [1/3] Dang kiem tra Python tren may...
where python >nul 2>&1
if %errorlevel%==0 (
    set "SYS_PYTHON=python"
) else (
    where py >nul 2>&1
    if %errorlevel%==0 (
        set "SYS_PYTHON=py"
    ) else (
        echo [LOI] Khong tim thay Python. Vui long cai Python 3.10+ tu https://www.python.org/
        echo       (Nho tick chon "Add python.exe to PATH" khi cai dat.)
        pause
        exit /b 1
    )
)

echo [2/3] Dang tao moi truong ao (.venv)...
%SYS_PYTHON% -m venv .venv
if %errorlevel% neq 0 (
    echo [LOI] Khong the tao moi truong ao .venv.
    pause
    exit /b 1
)

echo [3/3] Dang cai dat thu vien tu requirements.txt...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [LOI] Cai dat thu vien that bai. Hay kiem tra ket noi mang.
    pause
    exit /b 1
)

set "PYTHON_EXE=.venv\Scripts\python.exe"

:run_app
echo Dang khoi dong ung dung GUI...
"%PYTHON_EXE%" gui_app.py
if %errorlevel% neq 0 (
    echo.
    echo [LOI] Ung dung ket thuc voi ma loi %errorlevel%.
    pause
)
