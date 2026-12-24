@echo off
cd /d "%~dp0"
where py >nul 2>nul && (py serve.py & goto :eof)
where python >nul 2>nul && (python serve.py & goto :eof)
where npx >nul 2>nul && (start "" http://localhost:8080 & npx --yes http-server -p 8080 -c600 & goto :eof)
echo Install Python (python.org) or Node.js (nodejs.org), then run this file again.
pause
