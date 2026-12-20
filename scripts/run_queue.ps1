Set-Location (Split-Path -Parent $PSScriptRoot)

$status = git status --porcelain
if ($LASTEXITCODE -ne 0) {
    Write-Error "git status failed; queue stopped."
    exit 2
}
if ($status) {
    Write-Error "Working tree is not clean; queue stopped."
    $status | Write-Error
    exit 2
}

$python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $python = "python"
}

$logPath = Join-Path (Get-Location) "runs\queue.log"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $logPath) | Out-Null

$jobs = @(
    @{ RunId = "zeroth_s2_a090"; Config = "configs/zeroth_s2_cpu.yaml"; Alpha = "0.90" },
    @{ RunId = "zeroth_s2_a080"; Config = "configs/zeroth_s2_cpu.yaml"; Alpha = "0.80" },
    @{ RunId = "zeroth_s2_a070"; Config = "configs/zeroth_s2_cpu.yaml"; Alpha = "0.70" },
    @{ RunId = "main_cpu_rule_v1"; Config = "configs/main_cpu_rule.yaml" },
    @{ RunId = "main_cpu_llm_v1"; Config = "configs/main_cpu_llm.yaml" }
)

foreach ($job in $jobs) {
    $start = Get-Date
    Add-Content -Path $logPath -Value ("{0} START run_id={1} config={2}" -f $start.ToString("o"), $job.RunId, $job.Config)
    if ($job.ContainsKey("Alpha")) {
        & $python -m voicedeid.run_experiment --config $job.Config --run-id $job.RunId --vc-alpha $job.Alpha
    } else {
        & $python -m voicedeid.run_experiment --config $job.Config --run-id $job.RunId
    }
    $exitCode = $LASTEXITCODE
    $end = Get-Date
    Add-Content -Path $logPath -Value ("{0} END run_id={1} exit_code={2}" -f $end.ToString("o"), $job.RunId, $exitCode)
    if ($exitCode -ne 0) {
        Write-Warning ("run_id={0} failed with exit code {1}; continuing." -f $job.RunId, $exitCode)
    }
}
