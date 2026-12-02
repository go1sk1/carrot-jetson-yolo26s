param(
    [ValidateSet('Start','Status','Stop','Fetch')][string]$Action='Status',
    [ValidateRange(1,1800)][int]$Duration=1800
)
$ErrorActionPreference='Stop'
$sshArgs=@('-i',"$env:USERPROFILE\.ssh\carrot_jetson",'-o','BatchMode=yes',
    '-o','ConnectTimeout=5','-o','StrictHostKeyChecking=yes',
    '-o',"UserKnownHostsFile=$env:USERPROFILE\Documents\Codex\sidevision\evidence\jetson-remote-20261202\known_hosts")
$target='jetlink@192.168.55.55'
$root='/run/carrot-data/sidevision-yolo'
function Invoke-Observer([string]$Operation) {
    $result=& ssh @sshArgs $target "cd $root && venv/bin/python -B -m tools.sidevision.live_control $Operation"
    if ($LASTEXITCODE -ne 0) { throw "Jetson observer command failed: $Operation" }
    return $result
}
if ($Action -eq 'Fetch') {
    $status=(Invoke-Observer 'status') | ConvertFrom-Json
    if ($status.service_active) { throw '먼저 Stop으로 기록을 종료해 주세요.' }
    if (-not $status.run -or $status.run -notmatch '^/run/carrot-data/sidevision-yolo/live/runs/[0-9]{8}-[0-9]{6}-[a-f0-9]{6}$') {
        throw '완료된 시험 결과 경로가 없습니다.'
    }
    Invoke-Observer 'report' | Out-Host
    $folder=Join-Path "$env:USERPROFILE\Documents\Codex\sidevision\evidence\jetson-live-20261202\recordings" (Split-Path $status.run -Leaf)
    if (Test-Path -LiteralPath $folder) { throw "같은 결과가 이미 있습니다: $folder" }
    New-Item -ItemType Directory -Path $folder | Out-Null
    $files=@('report.html','meta.json','status.json','summary.json','observations.jsonl')
    if ($status.status.counts.processed -gt 0) { $files+=@('preview.mp4','preview-verification.json') }
    foreach ($file in $files) {
        & scp @sshArgs "${target}:$($status.run)/$file" "$folder\"
        if ($LASTEXITCODE -ne 0) { throw "다운로드 실패: $file" }
    }
    Write-Output "결과: $folder\report.html"
} elseif ($Action -eq 'Start') {
    Invoke-Observer "start --duration $Duration"
} else {
    Invoke-Observer $Action.ToLowerInvariant()
}
