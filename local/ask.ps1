# Runs Cerberus with the Ask Cerberus chatbot on a local Ollama model. Costs nothing, needs no key.
#   .\local\ask.ps1          start the API and the dashboard, then open http://localhost:3100/ask
#   .\local\ask.ps1 -Eval    run the test questions instead (add -Heldout for the held-out set)
param([switch]$Eval, [switch]$Heldout, [string]$Model = "cerberus-local", [int]$Port = 8000)

$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:11434"
$env:ANTHROPIC_API_KEY = "local-no-key-needed"   # replaces any real key in this window; Ollama ignores it
foreach ($name in "ASSISTANT", "ASSISTANT_SMALL", "COPILOT", "DISPUTE", "NARRATION") {
    Set-Item "env:CERBERUS_${name}_MODEL" $Model
}

Set-Location (Split-Path $PSScriptRoot)
try { Invoke-RestMethod "$env:ANTHROPIC_BASE_URL/api/version" -TimeoutSec 5 | Out-Null }
catch { Write-Host "Ollama is not running. Open the Ollama app, then try again."; exit 1 }

Write-Host "Loading $Model onto the graphics card..."
$warm = @{ model = $Model; keep_alive = "30m" } | ConvertTo-Json
try { Invoke-RestMethod "$env:ANTHROPIC_BASE_URL/api/generate" -Method Post -Body $warm -ContentType "application/json" -TimeoutSec 180 | Out-Null }
catch { Write-Host "Could not load $Model. See the setup lines at the top of local\Modelfile."; exit 1 }

if ($Eval) { & .\.venv\Scripts\python.exe scripts\eval_assistant.py --live $(if ($Heldout) { "--heldout" }) }
else {
    # The dashboard gets its own window. Close both windows to stop.
    $env:CERBERUS_API_URL = "http://127.0.0.1:$Port"
    $env:NEXT_PUBLIC_LIVE_API = "1"
    Start-Process cmd -ArgumentList "/k", "npm run dev -- -p 3100" -WorkingDirectory (Resolve-Path dashboard)
    Write-Host "Open http://localhost:3100/ask in about 15 seconds. Close both windows to stop."
    & .\.venv\Scripts\python.exe -m uvicorn cerberus.serving.app:app --app-dir src --host 127.0.0.1 --port $Port
}
