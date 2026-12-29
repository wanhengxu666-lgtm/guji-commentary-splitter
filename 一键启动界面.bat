chcp 65001
@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境 .venv\Scripts\python.exe
    echo 请先在项目根目录运行：
    echo   python -m venv .venv
    echo   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo 正在启动古籍注疏分离与分析本地界面（Streamlit）...
.\.venv\Scripts\python.exe -m streamlit run app.py
pause
