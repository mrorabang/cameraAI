param(
    [string]$RtspUser = "admin",
    [Parameter(Mandatory = $false)][string]$RtspPass = ""
)

$ErrorActionPreference = "Stop"
$Go2RtcDir = Join-Path (Split-Path $PSScriptRoot -Parent) "tools\go2rtc"
$ExePath = Join-Path $Go2RtcDir "go2rtc_windows_amd64.exe"
$YamlPath = Join-Path $Go2RtcDir "go2rtc.yaml"

if (-not (Test-Path $ExePath)) {
    throw "Không tìm thấy $ExePath"
}
if (-not (Test-Path $YamlPath)) {
    throw "Không tìm thấy $YamlPath"
}

if ($RtspPass) {
    $content = Get-Content $YamlPath -Raw
    if ($content -notmatch "default_query:") {
        $authBlock = "rtsp:`r`n  listen: `":8554`"`r`n  username: `"$RtspUser`"`r`n  password: `"$RtspPass`""
        $content = $content -replace "rtsp:\s*\r?\n\s*listen:\s*`":8554`"", $authBlock
        Set-Content -Path $YamlPath -Value $content -NoNewline -Encoding UTF8
        Write-Host "[OK] Đã bật mật khẩu RTSP ($RtspUser) trên cổng 8554."
    }
}

# Mở Windows Firewall cho cổng TCP 8554 (để Modem Viettel NAT vào)
New-NetFirewallRule -DisplayName "CameraAI go2rtc RTSP 8554" -Direction Inbound -Protocol TCP -LocalPort 8554 -Action Allow -ErrorAction SilentlyContinue | Out-Null

# Đăng ký Scheduled Task chạy ngầm khi bật máy (không hiện cửa sổ đen)
$Action = New-ScheduledTaskAction -Execute $ExePath -Argument "-config `"$YamlPath`"" -WorkingDirectory $Go2RtcDir
$Trigger = New-ScheduledTaskTrigger -AtLogOn
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit ([TimeSpan]::Zero)
Register-ScheduledTask -TaskName "CameraAI_go2rtc" -Action $Action -Trigger $Trigger -Settings $Settings -Force | Out-Null
Start-ScheduledTask -TaskName "CameraAI_go2rtc"

Write-Host "[OK] Đã cài tự chạy ngầm CameraAI_go2rtc và mở Firewall TCP 8554!"
