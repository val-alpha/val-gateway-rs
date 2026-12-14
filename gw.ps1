# Local helper for the val-gateway-rs admin API (not part of the repo).
# Run:  .\gw.ps1 <command>
#   summary          - usage summary grouped by model
#   logs [n]         - latest usage logs (default 10)
#   providers        - list providers
#   routes           - list routes
#   client-keys      - list client keys
#   chat <text>      - send a chat completion via route "nemotron"

$BaseUrl = "http://localhost:8010"
$Token   = "405cd51b9ceae85e9da8afa853d58b653e614857dc746fbd"
$ClientKey = "sk-gw-27053bbf74ccccf425485523fb70f772f1f4fc86ced4a62b"

$AdminHeaders = @{ Authorization = "Bearer $Token" }

function Invoke-Gw($Path, $Method = "GET", $Body = $null) {
    $params = @{
        Uri     = "$BaseUrl$Path"
        Method  = $Method
        Headers = $AdminHeaders
    }
    if ($Body) {
        $params["ContentType"] = "application/json"
        $params["Body"] = ($Body | ConvertTo-Json -Depth 10)
    }
    Invoke-RestMethod @params
}

switch ($args[0]) {
    "summary"     { Invoke-Gw "/admin/usage/summary?group_by=model" | ConvertTo-Json -Depth 6 }
    "logs"        { $n = if ($args[1]) { $args[1] } else { 10 }; Invoke-Gw "/admin/usage/logs?limit=$n" | ConvertTo-Json -Depth 6 }
    "providers"   { Invoke-Gw "/admin/providers" | ConvertTo-Json -Depth 6 }
    "routes"      { Invoke-Gw "/admin/routes" | ConvertTo-Json -Depth 6 }
    "client-keys" { Invoke-Gw "/admin/client-keys" | ConvertTo-Json -Depth 6 }
    "chat" {
        $text = if ($args[1]) { $args[1] } else { "Say hi in one word." }
        $body = @{
            model      = "nemotron"
            messages   = @(@{ role = "user"; content = $text })
            max_tokens = 256
        }
        Invoke-RestMethod -Uri "$BaseUrl/v1/chat/completions" -Method Post `
            -ContentType "application/json" `
            -Headers @{ Authorization = "Bearer $ClientKey" } `
            -Body ($body | ConvertTo-Json -Depth 10) |
            ConvertTo-Json -Depth 8
    }
    default {
        Write-Host "Usage: .\gw.ps1 <summary|logs|providers|routes|client-keys|chat 'message'>"
    }
}
