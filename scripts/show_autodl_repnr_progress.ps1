param(
    [string]$HostName = "connect.westb.seetacloud.com",
    [int]$Port = 44845,
    [string]$UserName = "root",
    [string]$HostKey = "SHA256:YFFffpHZJeEWfmNbSh7+lFkFouKticMqV3p6Rr278oM"
)

$Password = $env:LED_AUTODL_PASSWORD
$Plink = "C:\Program Files\PuTTY\plink.exe"
$Total = 257600
$LastSuccess = $null
$Host.UI.RawUI.WindowTitle = "LED Cloud RepNR Progress"

if (-not $Password) {
    Write-Host "Missing LED_AUTODL_PASSWORD." -ForegroundColor Red
    Read-Host "Press Enter to close"
    exit 2
}

$Remote = 'cd /root/autodl-tmp/LED_AutoDL/03_*; echo __PROGRESS__; tail -n 1 artifacts/paper_long/logs/repnr_shared_pretrain.jsonl 2>/dev/null; echo __GPU__; nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv,noheader,nounits; echo __BACKUP__; cat /root/autodl-fs/LED_RepNR_live/BACKUP_STEP.txt 2>/dev/null || echo 0'

while ($true) {
    $Output = & $Plink -batch -hostkey $HostKey -P $Port -l $UserName -pw $Password `
        $HostName $Remote 2>$null
    $ExitCode = $LASTEXITCODE
    Clear-Host
    Write-Host "LED Cloud RepNR Training Progress" -ForegroundColor Cyan
    Write-Host ""

    if ($ExitCode -ne 0) {
        Write-Host "SSH is temporarily unavailable. The remote watchdog is still active." -ForegroundColor Yellow
        if ($LastSuccess) {
            Write-Host ("Last successful refresh: {0:yyyy-MM-dd HH:mm:ss}" -f $LastSuccess)
        }
        Write-Host "Retrying in 10 seconds..."
        Start-Sleep -Seconds 10
        continue
    }

    $ProgressIndex = [Array]::IndexOf($Output, "__PROGRESS__")
    $GpuIndex = [Array]::IndexOf($Output, "__GPU__")
    $BackupIndex = [Array]::IndexOf($Output, "__BACKUP__")
    if ($ProgressIndex -lt 0 -or $GpuIndex -lt 0 -or $BackupIndex -lt 0) {
        Write-Host "Waiting for the remote training log..." -ForegroundColor Yellow
        Start-Sleep -Seconds 10
        continue
    }

    try {
        $Progress = $Output[$ProgressIndex + 1] | ConvertFrom-Json
        $Gpu = ($Output[$GpuIndex + 1] -split ',').Trim()
        $BackupStep = [int]$Output[$BackupIndex + 1]
        $Step = [int]$Progress.step
        $Elapsed = [double]$Progress.seconds
        $Percent = 100.0 * $Step / $Total
        $Speed = if ($Elapsed -gt 0) { $Step / $Elapsed } else { 0 }
        $Remaining = if ($Speed -gt 0) { ($Total - $Step) / $Speed } else { 0 }
        $Eta = (Get-Date).AddSeconds($Remaining)
        $Filled = [Math]::Min(40, [Math]::Floor($Percent / 2.5))
        $Bar = ("#" * $Filled).PadRight(40, "-")
        $LastSuccess = Get-Date

        Write-Host ("[{0}] {1:N2}%" -f $Bar, $Percent) -ForegroundColor Green
        Write-Host ""
        Write-Host ("Step: {0:N0} / {1:N0}" -f $Step, $Total)
        Write-Host ("Speed: {0:N2} steps/s" -f $Speed)
        Write-Host ("Loss: {0:N6}" -f [double]$Progress.loss)
        Write-Host ("Remaining: about {0}" -f [TimeSpan]::FromSeconds($Remaining).ToString("hh\:mm\:ss"))
        Write-Host ("Estimated finish: {0:yyyy-MM-dd HH:mm}" -f $Eta)
        Write-Host ""
        Write-Host ("GPU: {0}% | VRAM: {1} MiB | Temp: {2} C | Power: {3} W" -f $Gpu[0], $Gpu[1], $Gpu[2], $Gpu[3])
        Write-Host ("Persistent backup: step {0:N0}" -f $BackupStep)
        Write-Host ("Refreshed: {0:HH:mm:ss}" -f $LastSuccess) -ForegroundColor DarkGray
    } catch {
        Write-Host "Progress data is updating. Retrying in 10 seconds..." -ForegroundColor Yellow
    }

    Start-Sleep -Seconds 10
}
