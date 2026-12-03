# Arranca la app (LLM solo por API: claves OPENAI_API_KEY / GEMINI_API_KEY en .env).
# Uso:  .\arrancar.ps1
Set-Location $PSScriptRoot
Write-Host "[app] http://localhost:8000 ..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m app.server
