# Maintain a Windows loopback port forwarded to the Mac over SSH.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9:][A-Za-z0-9._:%-]*$')][string]$MacHost,
    [Parameter(Mandatory)][ValidateNotNullOrEmpty()][string]$MacUser,
    [ValidateRange(1, 65535)][int]$LocalPort = 8000,
    [ValidateRange(1, 65535)][int]$ModelPort = 8000,
    [ValidateRange(1, 65535)][int]$SshPort = 22
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ssh = (Get-Command ssh.exe -CommandType Application | Select-Object -First 1).Source
$sshArgs = @(
    '-N', '-T',
    '-o', 'BatchMode=yes',
    '-o', 'StrictHostKeyChecking=yes',
    '-o', 'ExitOnForwardFailure=yes',
    '-o', 'ServerAliveInterval=10',
    '-o', 'ServerAliveCountMax=3',
    '-o', 'ConnectTimeout=8',
    '-o', 'ForwardAgent=no',
    '-L', "127.0.0.1:${LocalPort}:127.0.0.1:$ModelPort",
    '-p', $SshPort, '-l', $MacUser, $MacHost
)
$retrySeconds = 1
Write-Host "Forwarding 127.0.0.1:$LocalPort to port $ModelPort on $MacHost. Press Ctrl+C to stop."
while ($true) {
    $uptime = [Diagnostics.Stopwatch]::StartNew()
    & $ssh @sshArgs
    $status = $LASTEXITCODE
    if ($status -in @(130, -1073741510)) { break } # SIGINT or Windows STATUS_CONTROL_C_EXIT
    if ($uptime.Elapsed.TotalSeconds -ge 60) { $retrySeconds = 1 }
    Write-Warning "SSH exited (status $status). Reconnecting in $retrySeconds s."
    Start-Sleep -Seconds $retrySeconds
    $retrySeconds = [Math]::Min(15, 2 * $retrySeconds)
}
