# Fast analysis pass over a set of raw recordings: low-frame-rate stitched band + person detections.
# Usage: powershell -File analyze_all.ps1 -OutDir ..\output\20261015 F:\DCIM\Camera01\VID_20261015_*.insv
#   -Sdk       first stitch each recording with the Insta360 Media SDK (<name>_sdk.mp4: seamless, levelled)
#              and analyse that instead of the raw dual-fisheye file
#   -Yaw <deg> rotate the panorama so the field sits in the analysed band (default: 180 raw, 0 SDK)
#   -Fps <n>   analysis frame rate (default 1; files are named <name>_<n>fps.mp4 / _<n>fps_dets.csv)
param(
    [Parameter(Mandatory = $true)][string]$OutDir,
    [switch]$Sdk,
    [string]$Yaw = "",
    [int]$Fps = 1,
    [Parameter(Mandatory = $true, Position = 0)][string[]]$Inputs
)
$py = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force $OutDir | Out-Null
foreach ($pattern in $Inputs) {
    foreach ($f in Get-ChildItem $pattern | Sort-Object Name) {
        $src = $f.FullName
        $fmt = "dfisheye"
        if ($Sdk) {
            $src = Join-Path $OutDir ($f.BaseName + "_sdk.mp4")
            $fmt = "equirect"
            if (-not (Test-Path $src)) {
                Write-Output "[$(Get-Date -Format HH:mm:ss)] sdk stitch $($f.Name)"
                & $py (Join-Path $PSScriptRoot "sdk_stitch.py") $f.FullName $src 2>&1 | Select-Object -Last 1
            }
        }
        $clip = Join-Path $OutDir ($f.BaseName + "_${Fps}fps.mp4")
        if (-not (Test-Path $clip)) {
            Write-Output "[$(Get-Date -Format HH:mm:ss)] stitch $($f.Name)"
            $yawArgs = @()
            if ($Yaw -ne "") { $yawArgs = @("--yaw", $Yaw) }
            & $py (Join-Path $PSScriptRoot "stitch.py") $src $clip --input-format $fmt @yawArgs --fps $Fps --no-audio --y1 0.78 2>&1 | Select-Object -Last 1
        }
        $dets = $clip -replace "\.mp4$", "_dets.csv"
        if (-not (Test-Path $dets)) {
            Write-Output "[$(Get-Date -Format HH:mm:ss)] detect $($f.Name)"
            & $py (Join-Path $PSScriptRoot "detect.py") $clip 2>&1 | Select-Object -Last 1
        }
    }
}
Write-Output "[$(Get-Date -Format HH:mm:ss)] all done"
