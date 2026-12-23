param(
    [Parameter(Mandatory = $true)]
    [string]$RunId,
    [string]$Config = "configs/main_cpu_llm_qwen4.yaml",
    [int]$ProcessId = 0,
    [int]$IntervalSeconds = 600,
    [int]$MaxRestarts = 3
)

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$runDir = Join-Path $root ("runs\" + $RunId)
$logPath = Join-Path $runDir "monitor.log"
$consolePath = Join-Path $runDir "console.log"
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }
New-Item -ItemType Directory -Force -Path $runDir | Out-Null

function Write-MonitorLog([string]$Message) {
    Add-Content -LiteralPath $logPath -Value ("{0} {1}" -f (Get-Date).ToString("o"), $Message)
}

function Get-Checkpoint {
    $rawPath = Join-Path $runDir "raw.jsonl"
    if (-not (Test-Path $rawPath)) {
        return [ordered]@{ raw_records = 0; last_record = $null }
    }
    $lines = @(Get-Content -LiteralPath $rawPath)
    $last = $null
    if ($lines.Count -gt 0) {
        try {
            $row = $lines[-1] | ConvertFrom-Json
            $last = [ordered]@{
                split = $row.split
                dialogue_id = $row.dialogue_id
                condition = $row.condition
            }
        } catch {}
    }
    return [ordered]@{ raw_records = $lines.Count; last_record = $last }
}

function Add-OperationalEvent($Event) {
    foreach ($name in @("manifest.json", "run_manifest.json")) {
        $path = Join-Path $runDir $name
        if (-not (Test-Path $path)) { continue }
        try {
            $data = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
            $events = @()
            if ($null -ne $data.operational_events) { $events = @($data.operational_events) }
            $data.operational_events = @($events + $Event)
            $json = $data | ConvertTo-Json -Depth 50
            [IO.File]::WriteAllText($path, $json, (New-Object Text.UTF8Encoding($false)))
        } catch {
            Write-MonitorLog ("MANIFEST_EVENT_WRITE_FAILED file={0} error={1}" -f $name, $_.Exception.Message)
        }
    }
}

function Get-RunStatus {
    $path = Join-Path $runDir "run_manifest.json"
    if (-not (Test-Path $path)) { return $null }
    try { return (Get-Content -LiteralPath $path -Raw | ConvertFrom-Json).run_status }
    catch { return $null }
}

function Get-LlmWindow {
    $path = Join-Path $runDir "llm_calls.jsonl"
    $now = [DateTimeOffset]::Now
    $cutoff = $now.AddMinutes(-30)
    $durations = @()
    $failures = 0
    $calls = 0
    if (Test-Path $path) {
        foreach ($line in @(Get-Content -LiteralPath $path -Tail 10000)) {
            try {
                # Windows PowerShell's ConvertFrom-Json rejects valid JSONL lines
                # containing escaped Unicode/newline text in response_preview.
                # The monitor only needs these scalar telemetry fields.
                $atText = [regex]::Match($line, '"recorded_at"\s*:\s*"([^"]+)"').Groups[1].Value
                $durationText = [regex]::Match($line, '"duration_s"\s*:\s*([0-9.eE+-]+)').Groups[1].Value
                if (-not $atText) { continue }
                $at = [DateTimeOffset]::Parse($atText)
                if ($at -ge $cutoff) {
                    $calls++
                    if ($line -match '"failure"\s*:\s*true' -or $line -match '"timed_out"\s*:\s*true') { $failures++ }
                    if ($durationText) { $durations += [double]$durationText }
                }
            } catch {}
        }
    }
    $avg = if ($durations.Count) { ($durations | Measure-Object -Average).Average } else { 0 }
    $failureRate = if ($calls) { $failures / $calls } else { 0 }
    return [ordered]@{
        calls_30m = $calls
        average_s_30m = [Math]::Round($avg, 6)
        failure_rate_30m = [Math]::Round($failureRate, 6)
    }
}

function Get-ProcessSnapshot([int]$Id) {
    try {
        $ids = New-Object System.Collections.Generic.List[int]
        $ids.Add($Id)
        $queue = New-Object System.Collections.Generic.Queue[int]
        $queue.Enqueue($Id)
        while ($queue.Count -gt 0) {
            $parent = $queue.Dequeue()
            foreach ($child in @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$parent" -ErrorAction SilentlyContinue)) {
                $childId = [int]$child.ProcessId
                if (-not $ids.Contains($childId)) {
                    $ids.Add($childId)
                    $queue.Enqueue($childId)
                }
            }
        }
        $processes = @($ids | ForEach-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue })
        if (-not $processes -or $processes.Count -eq 0) { throw "process not found" }
        $ram = ($processes | Measure-Object -Property WorkingSet64 -Sum).Sum
        $page = ($processes | Measure-Object -Property PagedMemorySize64 -Sum).Sum
        return [ordered]@{
            alive = $true
            pid = $Id
            process_count = $processes.Count
            ram_mb = [Math]::Round($ram / 1MB, 2)
            pagefile_mb = [Math]::Round($page / 1MB, 2)
        }
    } catch {
        return [ordered]@{ alive = $false; pid = $Id; process_count = 0; ram_mb = 0; pagefile_mb = 0 }
    }
}

function Get-OllamaSnapshot {
    try {
        return ((ollama ps 2>$null | Out-String -Width 300).Trim() -replace "`r|`n", " | ")
    } catch {
        return "ollama_ps_error"
    }
}

$restartCount = 0
$maxRamMb = 0
Write-MonitorLog ("WATCH_START run_id={0} pid={1} interval_s={2} max_restarts={3}" -f $RunId, $ProcessId, $IntervalSeconds, $MaxRestarts)

while ($true) {
    $proc = Get-ProcessSnapshot $ProcessId
    $llm = Get-LlmWindow
    $ollama = Get-OllamaSnapshot
    if ($proc.ram_mb -gt $maxRamMb) { $maxRamMb = $proc.ram_mb }
    Write-MonitorLog ("HEARTBEAT pid={0} alive={1} processes={2} ram_mb={3} pagefile_mb={4} llm={5} ollama_ps={6}" -f `
        $ProcessId, $proc.alive, $proc.process_count, $proc.ram_mb, $proc.pagefile_mb,
        ($llm | ConvertTo-Json -Compress), $ollama)

    if ($proc.alive) {
        Start-Sleep -Seconds $IntervalSeconds
        continue
    }

    $status = Get-RunStatus
    if ($status -eq "completed") {
        Write-MonitorLog ("COMPLETE run_status=completed max_ram_mb={0}" -f $maxRamMb)
        break
    }
    if ($restartCount -ge $MaxRestarts) {
        $checkpoint = Get-Checkpoint
        $gaveUp = [ordered]@{
            event = "watcher_gave_up"
            recorded_at = (Get-Date).ToString("o")
            restart_count = $restartCount
            resume_checkpoint = $checkpoint
        }
        Add-OperationalEvent $gaveUp
        Write-MonitorLog ("GAVE_UP restart_count={0} checkpoint={1}" -f $restartCount, ($checkpoint | ConvertTo-Json -Compress))
        break
    }

    $checkpoint = Get-Checkpoint
    $restartCount++
    $pendingEvent = [ordered]@{
        event = "watcher_restart_pending"
        recorded_at = (Get-Date).ToString("o")
        restart_count = $restartCount
        resume = $true
        resume_checkpoint = $checkpoint
        previous_pid = $ProcessId
    }
    Add-OperationalEvent $pendingEvent
    Write-MonitorLog ("RESTART_PENDING restart_count={0} after_seconds=60 checkpoint={1}" -f `
        $restartCount, ($checkpoint | ConvertTo-Json -Compress))
    Start-Sleep -Seconds 60

    $restartLog = Join-Path $runDir ("console_restart_{0}.log" -f $restartCount)
    $restartErr = Join-Path $runDir ("console_restart_{0}.err.log" -f $restartCount)
    $new = Start-Process -FilePath $python -ArgumentList @(
        "-m", "voicedeid.run_experiment", "--config", $Config,
        "--run-id", $RunId, "--resume", "--quiet"
    ) -WorkingDirectory $root -WindowStyle Minimized `
        -RedirectStandardOutput $restartLog -RedirectStandardError $restartErr -PassThru
    $ProcessId = $new.Id
    $restartEvent = [ordered]@{
        event = "watcher_restart"
        recorded_at = (Get-Date).ToString("o")
        restart_count = $restartCount
        resume = $true
        resume_checkpoint = $checkpoint
        previous_pid = $pendingEvent.previous_pid
        new_pid = $ProcessId
    }
    Add-OperationalEvent $restartEvent
    Write-MonitorLog ("RESTART_STARTED pid={0} restart_count={1} resume_checkpoint={2}" -f `
        $ProcessId, $restartCount, ($checkpoint | ConvertTo-Json -Compress))
    Start-Sleep -Seconds $IntervalSeconds
}
