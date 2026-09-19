# SatyaAI Python Service Startup Script
# This script starts the Python ML backend service

Write-Host "Starting SatyaAI Python ML Service..." -ForegroundColor Green
Write-Host "==========================================" -ForegroundColor Yellow

# Set working directory to Python server
Set-Location $PSScriptRoot\..\server\python

Write-Host "Working Directory: $(Get-Location)" -ForegroundColor Cyan

# Check if virtual environment exists and is functional
$useVenv = $false
if (Test-Path "venv_311\Scripts\python.exe") {
    $venvTest = & ".\venv_311\Scripts\python.exe" -c "import fastapi" 2>&1
    if ($LASTEXITCODE -eq 0) {
        $useVenv = $true
        Write-Host "Virtual environment healthy. Activating..." -ForegroundColor Green
        try {
            & "venv_311\Scripts\Activate.ps1"
        } catch {
            Write-Host "Venv activation skipped, using system Python" -ForegroundColor Yellow
        }
    } else {
        Write-Host "Virtual environment binary incompatible. Using system Python..." -ForegroundColor Yellow
    }
}

if (-not $useVenv) {
    Write-Host "Running with system Python..." -ForegroundColor Green
}

# Start Python service
Write-Host "Starting Python ML service..." -ForegroundColor Yellow
Write-Host "Service will be available at: http://localhost:8000" -ForegroundColor Cyan
Write-Host "API Docs: http://localhost:8000/api/docs" -ForegroundColor Cyan
Write-Host "Health Check: http://localhost:8000/health" -ForegroundColor Cyan
Write-Host ""

python main_api.py
