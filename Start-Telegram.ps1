param([string]$Container = 'maintidoc-san-streamlit-1', [switch]$Setup)
$ErrorActionPreference = 'Stop'
$envPath = Join-Path $PSScriptRoot '.env'
if (!(Test-Path -LiteralPath $envPath)) { throw 'Fichier .env absent.' }
function Read-Setting([string]$key) {
    $value = ''
    foreach ($line in (Get-Content -LiteralPath $envPath -Encoding UTF8)) {
        if ($line -match ('^\s*(?:export\s+)?' + [regex]::Escape($key) + '\s*=\s*(.*)$')) {
            $value = $Matches[1].Trim()
            if ($value.StartsWith('"') -and $value.EndsWith('"')) { $value = $value.Substring(1,$value.Length-2) }
            elseif ($value.StartsWith("'") -and $value.EndsWith("'")) { $value = $value.Substring(1,$value.Length-2) }
        }
    }
    return $value
}
$token = Read-Setting 'TELEGRAM_BOT_TOKEN'
if ($token -notmatch '^\d+:[A-Za-z0-9_-]+$') { throw 'TELEGRAM_BOT_TOKEN manquant ou invalide dans .env.' }
$id = ''
if (!$Setup) {
    $id = Read-Setting 'TELEGRAM_ALLOWED_USER_ID'
    if ($id -notmatch '^[1-9][0-9]*$') { throw 'Configurer TELEGRAM_ALLOWED_USER_ID, ou utiliser -Setup.' }
}
# Transmettre les paramètres par stdin, sans token en argument.
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$config = @{token=$token; allowed_id=$id} | ConvertTo-Json -Compress
$config | & docker exec -i $Container python -m core.agents.telegram_bot
if ($LASTEXITCODE -ne 0) { throw 'Le bot s est arrete avec une erreur.' }
