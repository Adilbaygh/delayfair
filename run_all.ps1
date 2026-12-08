# MPC-01: barcha hisoblashlarni qayta bajarish (PowerShell)
# Ishga tushirish:  powershell -ExecutionPolicy Bypass -File .\run_all.ps1
$ErrorActionPreference = "Continue"   # xatolar $LASTEXITCODE orqali tekshiriladi
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Host "== 0. .venv yaratilmoqda va paketlar o'rnatilmoqda"
    python -m venv .venv
    & $py -m pip install --upgrade pip
    if (Test-Path "requirements-lock.txt") {
        & $py -m pip install -r requirements-lock.txt   # pinned versions (paper, v1.2.4)
    } else {
        & $py -m pip install -r requirements.txt
    }
}

function Invoke-Step($title, [string[]]$cmdArgs) {
    Write-Host "== $title"
    $sw = [Diagnostics.Stopwatch]::StartNew()
    & $py @cmdArgs
    if ($LASTEXITCODE -ne 0) { throw "Xato: $title (exit $LASTEXITCODE)" }
    Write-Host ("   tayyor, {0:N0} s" -f $sw.Elapsed.TotalSeconds)
}

Invoke-Step "1. Testlar"                              @("-m", "pytest", "-q", "tests")
Invoke-Step "2. 300 ta tasodifiy daraxtda tekshiruv"   @("scripts\verify_random.py", "300")
Invoke-Step "3. Reprezentativ tarmoq (jadval, rasm)"   @("scripts\network_study.py")
Invoke-Step "4. Hisoblash vaqti va rho aniqligi"       @("scripts\scaling_and_tightness.py")
Invoke-Step "5. Taqriz va audit izohlarini tekshirish"  @("scripts\review_checks.py")
Invoke-Step "6. Maqola rasmlari 1-4 (paper\)"          @("scripts\paper_figures.py")

Write-Host "Hammasi tayyor: natijalar results\, figures\ va paper\ papkalarida"
