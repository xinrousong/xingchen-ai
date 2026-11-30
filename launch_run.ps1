# 星辰 - 启动训练（自动续训：检测 latest.pt 则接着跑，不清空日志）
# 实测长跑 tok/s ~2000；此前注释里的 6.3k 是漏乘 grad_accum 的虚报值，已作废
$py   = "D:\dsh-demo\ComfyUI_windows_portable\python_embeded\python.exe"
$root = "D:\dsh-demo\xingchen"
Set-Location $root

$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
           Where-Object { $_.CommandLine -like "*train.py*mix-run*" }
if ($running) {
    Write-Host "训练已在运行（PID $($running.ProcessId)），未重复启动。" -ForegroundColor Yellow
} else {
    # 续训检测：latest.pt 存在就传 --resume，否则 train.py 会从 iter 0 重来并清空日志
    $latest = Join-Path $root "checkpoints-base-run\latest.pt"
    $resumeArgs = @()
    if (Test-Path $latest) {
        $resumeArgs = @("--resume", $latest)
        Write-Host "检测到 latest.pt，从存档点续训（日志保留）" -ForegroundColor Green
    } else {
        Write-Host "未检测到 latest.pt，从头开始训练" -ForegroundColor Yellow
    }
    Write-Host "启动训练：configs\mix-run.yaml（batch 8 x accum 1）" -ForegroundColor Cyan
    $trainArgs = @("-u", "scripts\train.py", "--config", "configs\mix-run.yaml") + $resumeArgs
    Start-Process -FilePath $py -ArgumentList $trainArgs -WorkingDirectory $root -WindowStyle Minimized
    Write-Host "等待 40 秒加载..." -ForegroundColor Gray
    Start-Sleep -Seconds 40
}

$wd = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
      Where-Object { $_.CommandLine -like "*temp_watch.py*" }
if (-not $wd) {
    Start-Process -FilePath $py -ArgumentList "-u","scripts\temp_watch.py" -WorkingDirectory $root -WindowStyle Minimized
    Write-Host "看门狗已启动（80C 暂停 / 90C 终止）" -ForegroundColor Cyan
} else { Write-Host "看门狗已在运行" -ForegroundColor Yellow }

$mn = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
      Where-Object { $_.CommandLine -like "*monitor.py*" }
if (-not $mn) {
    Start-Process -FilePath $py -ArgumentList "-u","scripts\monitor.py","--log","checkpoints-base-run\train_log.jsonl" -WorkingDirectory $root -WindowStyle Minimized
    Write-Host "面板已启动 http://127.0.0.1:8765" -ForegroundColor Cyan
} else { Write-Host "面板已在运行" -ForegroundColor Yellow }

Start-Sleep -Seconds 2
Write-Host ""
Write-Host "=== 状态 ===" -ForegroundColor Green
Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match 'train\.py|temp_watch\.py|monitor\.py' } |
    ForEach-Object {
        $k = "面板"
        if ($_.CommandLine -match 'train\.py') { $k = "训练" }
        elseif ($_.CommandLine -match 'temp_watch') { $k = "看门狗" }
        [PSCustomObject]@{ 角色 = $k; PID = $_.ProcessId }
    } | Format-Table -AutoSize | Out-String | Write-Host
