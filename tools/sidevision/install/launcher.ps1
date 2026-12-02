param([ValidateSet('Install','Drive','Start','Stop','Status','Wifi')][string]$Stage='Install')
$ErrorActionPreference='Stop'
$packageRoot=Split-Path -Parent $PSScriptRoot
$privateRoot=Join-Path $env:USERPROFILE '.config\sidevision'
New-Item -ItemType Directory -Force -Path $privateRoot | Out-Null
$configPath=Join-Path $privateRoot 'cloud-settings.json'
$rcloneConfig=Join-Path $privateRoot 'rclone.conf'
$rclone=Join-Path $PSScriptRoot 'rclone.exe'
$destination='/run/carrot-data/sidevision-learning'
if ($Stage -eq 'Drive') {
    $folderId=Read-Host 'Google Drive folder ID (젯슨누적학습 주소의 마지막 부분)'
    if ($folderId -notmatch '^[A-Za-z0-9_-]{10,}$') { throw 'Invalid Drive folder ID' }
    # OAuth output may contain tokens. Never echo it or write it into logs.
    & $rclone --config $rcloneConfig config create sidevision-drive drive scope drive root_folder_id $folderId 1>$null
    if ($LASTEXITCODE -ne 0) { throw 'Google 로그인이 완료되지 않았습니다.' }
    $cloud=@{folder_id=$folderId;remote='sidevision-drive';rclone=$rclone;rclone_config=$rcloneConfig}
    [IO.File]::WriteAllText($configPath,($cloud|ConvertTo-Json),[Text.UTF8Encoding]::new($false))
    & icacls.exe $privateRoot /inheritance:r /grant:r "${env:USERNAME}:(OI)(CI)F" | Out-Null
    $repoPath=Read-Host '기존 PC carrot-jetson 폴더 (Enter = 기본 경로)'
    if (-not $repoPath) { $repoPath=Join-Path $env:USERPROFILE 'Documents\Codex\sidevision\carrot-jetson' }
    $pcConfig=Join-Path $repoPath 'sidevision-data\config'
    if (Test-Path -LiteralPath (Join-Path $repoPath 'tools\sidevision\gui.py')) {
        New-Item -ItemType Directory -Force -Path $pcConfig | Out-Null
        Copy-Item -LiteralPath $configPath -Destination (Join-Path $pcConfig 'cloud-settings.json')
    }
    Write-Host 'PC Drive 연결 완료. 젯슨에는 설치할 때 별도로 전달됩니다.'
    exit 0
}
$jetsonHost=Read-Host 'Jetson IP (예: 192.168.55.55)'
if ($jetsonHost -notmatch '^[a-zA-Z0-9][a-zA-Z0-9.-]{0,252}$') { throw 'Invalid host' }
$sshTarget='jetlink@'+$jetsonHost
$sshOptions=@()
$identity=Join-Path $env:USERPROFILE '.ssh\carrot_jetson'
if (Test-Path -LiteralPath $identity) { $sshOptions=@('-i',$identity) }
if ($Stage -eq 'Install') {
    $payload=Join-Path $PSScriptRoot 'payload.zip'
    $expected=(Get-Content -LiteralPath (Join-Path $PSScriptRoot 'release.json') -Raw|ConvertFrom-Json).payload_sha256
    if ((Get-FileHash -LiteralPath $payload -Algorithm SHA256).Hash.ToLower() -ne $expected) {throw 'Payload checksum mismatch'}
    $remoteStage='/home/jetlink/sidevision-setup-'+(Get-Date -Format 'yyyyMMddHHmmss')
    & ssh @sshOptions -t $sshTarget "mkdir -m 700 '$remoteStage'"
    if ($LASTEXITCODE -ne 0) { throw 'SSH connection failed' }
    & scp @sshOptions $payload "${sshTarget}:$remoteStage/payload.zip"
    if ($LASTEXITCODE -ne 0) {throw 'Payload transfer failed'}
    & ssh @sshOptions -t $sshTarget "python3 -m zipfile -e '$remoteStage/payload.zip' '$remoteStage/payload'"
    if ($LASTEXITCODE -ne 0) {throw 'Payload extraction failed'}
    if ((Read-Host '핫스팟/Wi-Fi를 연결할까요? y / Enter=건너뛰기') -eq 'y') {
        & ssh @sshOptions -t $sshTarget "cd '$remoteStage/payload' && sudo python3 -B -m tools.sidevision.device_setup wifi"
        if ($LASTEXITCODE -ne 0) {throw 'Hotspot setup failed'}
    }
    if ((Test-Path -LiteralPath $rcloneConfig) -and (Test-Path -LiteralPath $configPath)) {
        & ssh @sshOptions $sshTarget "mkdir -m 700 '$remoteStage/payload/private'"
        if ($LASTEXITCODE -ne 0) {throw 'Private staging preparation failed'}
        & scp @sshOptions $rcloneConfig $configPath "${sshTarget}:$remoteStage/payload/private/"
        if ($LASTEXITCODE -ne 0) {throw 'Drive configuration transfer failed'}
        & ssh @sshOptions $sshTarget "chmod 600 '$remoteStage/payload/private/rclone.conf' '$remoteStage/payload/private/cloud-settings.json'"
        if ($LASTEXITCODE -ne 0) {throw 'Private file permissions failed'}
    }
    & ssh @sshOptions -t $sshTarget "cd '$remoteStage/payload' && sudo python3 -B install.py"
    if ($LASTEXITCODE -ne 0) {throw 'Installation failed; transferred evidence retained'}
    Write-Host '설치 완료. 수집 서비스는 아직 시작하지 않았습니다.'
} elseif ($Stage -eq 'Start') {
    & ssh @sshOptions -t $sshTarget "set -e; sudo systemctl enable --now sidevision-review-observer.service sidevision-review-usb.service sidevision-review-rlogs.service; if test -f /etc/systemd/system/sidevision-review-drive.service; then sudo systemctl enable --now sidevision-review-drive.service; fi"
} elseif ($Stage -eq 'Stop') {
    & ssh @sshOptions -t $sshTarget "set -e; sudo systemctl disable --now sidevision-review-observer.service sidevision-review-usb.service sidevision-review-rlogs.service; if test -f /etc/systemd/system/sidevision-review-drive.service; then sudo systemctl disable --now sidevision-review-drive.service; fi"
} elseif ($Stage -eq 'Wifi') {
    & ssh @sshOptions -t $sshTarget "cd '$destination' && sudo python3 -B -m tools.sidevision.device_setup wifi"
} else {
    & ssh @sshOptions $sshTarget "systemctl is-active sidevision-review-observer.service sidevision-review-usb.service sidevision-review-rlogs.service sidevision-review-drive.service; cat '$destination/candidates/recorder-status.json' '$destination/candidates/rlog-status.json' '$destination/candidates/usb-status.json' '$destination/candidates/cloud-status.json' 2>/dev/null"
}
if ($LASTEXITCODE -ne 0) {throw '작업 결과를 확인하세요.'}
