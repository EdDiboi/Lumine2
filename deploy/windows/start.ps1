# Run the installed Windows client from any working directory.
[CmdletBinding()]
param(
    [uri]$ServerUrl = 'http://127.0.0.1:8000',
    [ValidateSet('en', 'cn')][string]$Language = 'en',
    [string]$ProcessName,
    [string]$Instruction,
    [ValidateRange(1, 2147483647)][int]$MonitorIndex = 1,
    [ValidateRange(0, 2147483647)][int]$MaxSteps = 5,
    [ValidateRange(1, 100)][int]$JpegQuality = 95,
    [ValidateSet(360, 540, 720)][int]$FrameHeight = 720,
    [switch]$CaptureAfterAction,
    [switch]$LogFrames,
    [switch]$CheckServer,
    [string]$Screenshot
)
$ErrorActionPreference = 'Stop'
$repo = (Get-Item -LiteralPath $PSScriptRoot).Parent.Parent.FullName
$client = Join-Path $repo 'client'
$python = Join-Path $client '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Install the Windows environment with client\install.ps1 -GenshinLan first.'
}
if ($ServerUrl.Scheme -notin @('http', 'https') -or -not $ServerUrl.IsAbsoluteUri -or $ServerUrl.UserInfo) {
    throw 'Use an absolute HTTP or HTTPS server URL without credentials.'
}
if (-not $ServerUrl.IsLoopback -and $ServerUrl.Scheme -ne 'https') {
    throw 'Use HTTPS for the Mac LAN address or use the SSH tunnel on http://127.0.0.1.'
}
$clientArgs = @('--server-url', $ServerUrl.AbsoluteUri, '--game', "genshin_impact_$Language",
    '--jpeg-quality', $JpegQuality, '--frame-height', $FrameHeight)
if ($ProcessName) { $clientArgs += @('--process-name', $ProcessName) }
if ($Instruction) { $clientArgs += @('--instruction', $Instruction) }
if ($CheckServer) {
    if (-not $Screenshot) { $Screenshot = Join-Path $repo 'server\tests\test_data\screenshots\room.png' }
    $clientArgs += @('--check-server', (Resolve-Path -LiteralPath $Screenshot).Path)
} else {
    if ($Screenshot) { throw 'Use -CheckServer with -Screenshot.' }
    $clientArgs += @('--monitor-index', $MonitorIndex, '--max-steps', $MaxSteps)
    if ($CaptureAfterAction) { $clientArgs += '--capture-after-action' }
    if (-not $LogFrames) { $clientArgs += '--no-frame-log' }
}
Push-Location -LiteralPath $client
try {
    & $python -m lumine2_client @clientArgs
    if ($LASTEXITCODE -ne 0) { throw "Client exited with status $LASTEXITCODE." }
} finally {
    Pop-Location
}
