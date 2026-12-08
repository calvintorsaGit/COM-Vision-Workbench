param(
    [switch]$Gpu
)

$ErrorActionPreference = "Stop"
$InfraDir = Split-Path -Parent $PSScriptRoot
Push-Location $InfraDir
try {
    $argsList = @("compose", "--env-file", "..\.env", "-f", "docker-compose.yml")
    if ($Gpu) {
        $argsList += @("-f", "docker-compose.gpu.yml")
    }
    $argsList += @("up", "-d", "--build")
    & docker @argsList
    docker compose ps
}
finally {
    Pop-Location
}
