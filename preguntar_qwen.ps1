# Le pregunta a Qwen (Ollama, local) sobre el codigo de baby_gpt.py, con el archivo ENTERO.
# Uso, desde PowerShell:
#   powershell -ExecutionPolicy Bypass -File "D:\baby gpt\preguntar_qwen.ps1" "que hace la mascara en la atencion?"
# Sin pregunta, le pide una explicacion general.
# Por que no pegarlo en "ollama run": el contexto de fabrica corta el principio de un texto largo sin avisar, y el
# pegado de varias lineas usa """ como marca, que el codigo tiene adentro (docstrings).
param(
    [string]$Pregunta = "Explicame que hace este codigo, parte por parte.",
    [string]$Archivo = (Join-Path $PSScriptRoot "baby_gpt.py"),
    [string]$Modelo = "qwen3:4b",
    [int]$Contexto = 8192          # entra el archivo entero; mas de ~12000 desborda los 4 GB de la placa
)
$codigo = Get-Content $Archivo -Raw -Encoding UTF8
$prompt = @"
Este es el codigo completo de un GPT chico escrito en Python con PyTorch (el archivo entero, no falta nada):

=== INICIO DEL ARCHIVO ===
$codigo
=== FIN DEL ARCHIVO ===

Responde en castellano, basandote solo en lo que esta en el archivo (no inventes codigo que no esta).
Pregunta: $Pregunta
"@
$cuerpo = @{ model = $Modelo; prompt = $prompt; stream = $false; think = $false
             options = @{ num_ctx = $Contexto } } | ConvertTo-Json -Depth 4
$bytes = [Text.Encoding]::UTF8.GetBytes($cuerpo)          # UTF-8 explicito: si no, los acentos llegan rotos
Write-Host "Preguntando a $Modelo (puede tardar unos minutos)..." -ForegroundColor DarkGray
$r = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/generate" -Method Post -Body $bytes `
        -ContentType "application/json; charset=utf-8" -UseBasicParsing -TimeoutSec 1800
$json = [Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray()) | ConvertFrom-Json
[Console]::OutputEncoding = [Text.Encoding]::UTF8
# Qwen3 a veces piensa en voz alta aunque se le pida que no: se muestra solo lo que viene despues de </think>
$resp = $json.response
if ($resp -match '(?s)</think>(.*)$') { $resp = $Matches[1].Trim() }
Write-Output $resp
Write-Host ("`n[leyo {0} tokens de entrada, de un maximo de {1}]" -f $json.prompt_eval_count, $Contexto) -ForegroundColor DarkGray
