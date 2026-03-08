@echo off
echo Starting SatyaAI Backend Services...
echo.

echo [1/3] Starting Node.js Backend (Port 5001)...
start "Node.js Backend" cmd /k "cd /d %~dp0 && npm run dev:node"

echo [2/3] Starting Python ML Service (Port 8000)...
timeout /t 3 /nobreak >nul
start "Python ML Service" cmd /k "cd /d %~dp0 && npm run dev:python"

echo [3/3] Starting Frontend Dev Server (Port 5173)...
timeout /t 3 /nobreak >nul
start "Frontend Dev Server" cmd /k "cd /d %~dp0\client && npm run dev"

echo.
echo All services are starting in separate windows...
echo.
echo Service URLs:
echo   Frontend:     http://localhost:5173
echo   Node Backend: http://localhost:5001
echo   Python ML:    http://localhost:8000
echo.
echo Wait 30-60 seconds for all services to fully initialize.
echo Press any key to open the dashboard in your browser...
pause >nul
start http://localhost:5173

echo.
echo To stop all services, close the opened windows or press Ctrl+C in each.
pause
