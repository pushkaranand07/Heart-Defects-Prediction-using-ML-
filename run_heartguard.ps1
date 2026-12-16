# HeartGuard 2.0 Unified Launcher
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "   HEARTGUARD 2.0 - Clinical Decision Support Platform    " -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Cyan

$backendDir = Join-Path $PSScriptRoot "backend"
$frontendDir = Join-Path $PSScriptRoot "frontend"

Write-Host "`n[1/2] Starting FastAPI Backend on http://127.0.0.1:8000..." -ForegroundColor Yellow
$backendProcess = Start-Process -FilePath "py" -ArgumentList "-3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload" -WorkingDirectory $backendDir -PassThru

Start-Sleep -Seconds 3

Write-Host "[2/2] Starting React Vite Frontend on http://localhost:5173..." -ForegroundColor Yellow
$frontendProcess = Start-Process -FilePath "cmd.exe" -ArgumentList "/c npm run dev" -WorkingDirectory $frontendDir -PassThru

Write-Host "`nHeartGuard 2.0 is up and running!" -ForegroundColor Green
Write-Host "   Frontend Doctor Dashboard: http://localhost:5173" -ForegroundColor White
Write-Host "   FastAPI Swagger API Docs:  http://127.0.0.1:8000/docs" -ForegroundColor White
Write-Host "`nPress Ctrl+C or close this window when done.`n" -ForegroundColor DarkGray
