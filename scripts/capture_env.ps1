param(
    [Parameter(Mandatory = $true)]
    [string]$RunDir,
    [string]$Model = "qwen4:latest"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$envDir = Join-Path $RunDir "env"
New-Item -ItemType Directory -Force -Path $envDir | Out-Null

# This variable is inherited by the runner and any Ollama client it starts.
$env:OLLAMA_KEEP_ALIVE = "-1"

ollama --version | Out-File -FilePath (Join-Path $envDir "ollama_version.txt") -Encoding utf8
ollama show $Model | Out-File -FilePath (Join-Path $envDir "ollama_show.txt") -Encoding utf8
ollama show $Model --modelfile | Out-File -FilePath (Join-Path $envDir "ollama_modelfile.txt") -Encoding utf8
ollama list | Out-File -FilePath (Join-Path $envDir "ollama_list.txt") -Encoding utf8

$blob = Get-ChildItem -Path (Join-Path $env:USERPROFILE ".ollama\models\blobs") `
    -Filter "sha256-daea797ee6a0*" -File | Select-Object -First 1
if (-not $blob) {
    throw "qwen4 model blob beginning daea797ee6a0 was not found"
}
Get-FileHash -Algorithm SHA256 -LiteralPath $blob.FullName |
    Format-List Algorithm,Hash,Path |
    Out-File -FilePath (Join-Path $envDir "model_blob_sha256.txt") -Encoding utf8

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }
& $python -m pip freeze | Out-File -FilePath (Join-Path $envDir "pip_freeze.txt") -Encoding utf8
& $python --version 2>&1 | Out-File -FilePath (Join-Path $envDir "python_version.txt") -Encoding utf8

@(
    "CapturedAt=$((Get-Date).ToString('o'))"
    "Computer=$env:COMPUTERNAME"
    "OS:"
    (Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber,OSArchitecture | Format-List | Out-String)
    "CPU:"
    (Get-CimInstance Win32_Processor | Select-Object Name,Manufacturer,NumberOfLogicalProcessors,MaxClockSpeed | Format-List | Out-String)
    "RAM:"
    (Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory | Format-List | Out-String)
) | Out-File -FilePath (Join-Path $envDir "os_cpu_ram.txt") -Encoding utf8

nvidia-smi | Out-File -FilePath (Join-Path $envDir "nvidia-smi.txt") -Encoding utf8

powercfg /query SCHEME_CURRENT SUB_SLEEP STANDBYIDLE |
    Out-File -FilePath (Join-Path $envDir "power_standby_before.txt") -Encoding utf8
powercfg /query SCHEME_CURRENT SUB_SLEEP HIBERNATEIDLE |
    Out-File -FilePath (Join-Path $envDir "power_hibernate_before.txt") -Encoding utf8
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /query SCHEME_CURRENT SUB_SLEEP STANDBYIDLE |
    Out-File -FilePath (Join-Path $envDir "power_standby_after.txt") -Encoding utf8
powercfg /query SCHEME_CURRENT SUB_SLEEP HIBERNATEIDLE |
    Out-File -FilePath (Join-Path $envDir "power_hibernate_after.txt") -Encoding utf8

Get-ChildItem Env: |
    Where-Object { $_.Name -match "^OLLAMA" } |
    Sort-Object Name |
    ForEach-Object { "$($_.Name)=$($_.Value)" } |
    Out-File -FilePath (Join-Path $envDir "ollama_environment.txt") -Encoding utf8

Write-Output "Environment captured in $envDir"
