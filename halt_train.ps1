# 停止训练 / 看门狗 / 面板（只杀这三个，不动其它 python 进程）
$targets = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
           Where-Object { $_.CommandLine -match 'train\.py|temp_watch\.py|monitor\.py' }
if (-not $targets) {
    Write-Host "没有在跑的训练相关进程。" -ForegroundColor Yellow
    exit 0
}
foreach ($p in $targets) {
    $kind = "面板"
    if ($p.CommandLine -match 'train\.py') { $kind = "训练" }
    elseif ($p.CommandLine -match 'temp_watch') { $kind = "看门狗" }
    Write-Host "停止 $kind (PID $($p.ProcessId))..."
    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
}
Write-Host "已停止 $($targets.Count) 个进程。" -ForegroundColor Green
