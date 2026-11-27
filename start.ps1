# Starts the YouTube Sentiment app on http://127.0.0.1:8300
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path ".venv")) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -q -r requirements.txt
if (-not (Test-Path ".env")) { Copy-Item ".env.example" ".env"; Write-Host "Created .env - open it, add your YouTube key, then run this script again." -ForegroundColor Yellow; exit }
Write-Host "Open http://127.0.0.1:8300 (the model server must be running on port 8200)" -ForegroundColor Green
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8300
