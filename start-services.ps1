# SatyaAI Services Startup Script
Write-Host "Starting SatyaAI Backend Services..." -ForegroundColor Cyan
Write-Host ""

Write-Host "[1/3] Starting Node.js Backend (Port 5001)..." -ForegroundColor Yellow
Start-Process -FilePath "cmd" -ArgumentList "/k", "cd /d `"$PWD`" && npm run dev:node" -WindowStyle Normal

Write-Host "[2/3] Starting Python ML Service (Port 8000)..." -ForegroundColor Yellow
Start-Sleep -Seconds 3
Start-Process -FilePath "cmd" -ArgumentList "/k", "cd /d `"$PWD`" && npm run dev:python" -WindowStyle Normal

Write-Host "[3/3] Starting Frontend Dev Server (Port 5173)..." -ForegroundColor Yellow
Start-Sleep -Seconds 3
Set-Location client
Start-Process -FilePath "cmd" -ArgumentList "/k", "cd /d `"$PWD`" && npm run dev" -WindowStyle Normal
Set-Location ..

Write-Host ""
Write-Host "All services are starting in separate windows..." -ForegroundColor Green
Write-Host ""
Write-Host "Service URLs:" -ForegroundColor White
Write-Host "  Frontend:     http://localhost:5173" -ForegroundColor Cyan
Write-Host "  Node Backend: http://localhost:5001" -ForegroundColor Cyan
Write-Host "  Python ML:    http://localhost:8000" -ForegroundColor Cyan
Write-Host ""
Write-Host "Wait 30-60 seconds for all services to fully initialize." -ForegroundColor Yellow
Write-Host "Press any key to open the dashboard in your browser..." -ForegroundColor White
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
Start-Process "http://localhost:5173"

Write-Host ""
Write-Host "To stop all services, close the opened windows or press Ctrl+C in each." -ForegroundColor Gray
Write-Host "Press any key to exit..." -ForegroundColor White
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
