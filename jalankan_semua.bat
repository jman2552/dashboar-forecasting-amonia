@echo off
setlocal
cd /d "%~dp0"

set CONDA_ENV=fedformer

echo Menjalankan sistem pemantau amonia kolam nila di conda env: %CONDA_ENV%
echo Folder kerja: %CD%

where conda >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Perintah 'conda' tidak ditemukan di PATH. Buka Anaconda Prompt lalu jalankan ulang skrip ini.
    pause
    exit /b 1
)

start "1. Training Berkelanjutan (latih_terus)" cmd /k "call conda activate %CONDA_ENV% && python latih_terus.py --terus"
timeout /t 2 /nobreak >nul
start "2. Loop Prediksi (predict_loop)" cmd /k "call conda activate %CONDA_ENV% && python predict_loop.py"
timeout /t 2 /nobreak >nul
start "3. Dasbor Streamlit" cmd /k "call conda activate %CONDA_ENV% && streamlit run dashboard.py"

echo Ketiga proses telah dibuka di jendela terpisah.
endlocal
