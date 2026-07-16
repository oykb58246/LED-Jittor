param(
    [int]$MaxHours = 12
)

$ErrorActionPreference = "Continue"
$HostName = "connect.westb.seetacloud.com"
$Port = 45694
$UserName = "root"
$HostKey = "SHA256:YFFffpHZJeEWfmNbSh7+lFkFouKticMqV3p6Rr278oM"
$Password = $env:LED_AUTODL_PASSWORD
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$LocalWatchdog = Join-Path $PSScriptRoot "watch_repnr_autodl.sh"
$RecoveryLog = Join-Path $ProjectRoot "artifacts\paper_long\logs\autodl_recovery.log"
$Plink = "C:\Program Files\PuTTY\plink.exe"
$Pscp = "C:\Program Files\PuTTY\pscp.exe"
$Deadline = (Get-Date).AddHours($MaxHours)

New-Item -ItemType Directory -Force -Path (Split-Path $RecoveryLog) | Out-Null

function Write-RecoveryLog([string]$Message) {
    "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message |
        Add-Content -LiteralPath $RecoveryLog -Encoding UTF8
}

if (-not $Password) {
    Write-RecoveryLog "LED_AUTODL_PASSWORD is missing; recovery cannot start."
    exit 2
}

Write-RecoveryLog "Recovery monitor started."
while ((Get-Date) -lt $Deadline) {
    $Reachable = Test-NetConnection $HostName -Port $Port -WarningAction SilentlyContinue
    if (-not $Reachable.TcpTestSucceeded) {
        Write-RecoveryLog "SSH port is unavailable; retrying in 30 seconds."
        Start-Sleep -Seconds 30
        continue
    }

    Write-RecoveryLog "SSH port recovered; uploading watchdog."
    & $Pscp -batch -hostkey $HostKey -P $Port -pw $Password `
        $LocalWatchdog "${UserName}@${HostName}:/root/autodl-tmp/watch_repnr_autodl.sh"
    if ($LASTEXITCODE -ne 0) {
        Write-RecoveryLog "Watchdog upload failed; retrying."
        Start-Sleep -Seconds 30
        continue
    }

    $Remote = 'chmod +x /root/autodl-tmp/watch_repnr_autodl.sh; nohup /root/autodl-tmp/watch_repnr_autodl.sh >/root/autodl-tmp/repnr_watchdog_launcher.log 2>&1 </dev/null & sleep 3; pgrep -af watch_repnr_autodl.sh; cd /root/autodl-tmp/LED_AutoDL/03_Jittor复现; tail -n 2 artifacts/paper_long/logs/repnr_shared_pretrain.jsonl 2>/dev/null || true'
    $Output = & $Plink -batch -hostkey $HostKey -P $Port -l $UserName -pw $Password `
        $HostName $Remote 2>&1
    $Output | Add-Content -LiteralPath $RecoveryLog -Encoding UTF8
    if ($LASTEXITCODE -eq 0 -and ($Output -match "watch_repnr_autodl.sh")) {
        Write-RecoveryLog "Remote watchdog is active; recovery monitor completed."
        exit 0
    }

    Write-RecoveryLog "Remote watchdog launch was not verified; retrying."
    Start-Sleep -Seconds 30
}

Write-RecoveryLog "Recovery deadline reached without a verified SSH connection."
exit 1
