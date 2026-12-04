# Windows için "ML Master.exe" klasörü, taşınabilir ZIP ve (Inno Setup kuruluysa) kurulum dosyası üretir.
# Kullanım (PowerShell):  powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
# Gereksinim: python.org'dan Python 3.10+ ("tcl/tk" seçeneği işaretli; varsayılan olarak öyledir).
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Python = if ($env:PYTHON) { $env:PYTHON } else { "python" }
& $Python -c "import tkinter" ; if ($LASTEXITCODE -ne 0) { throw "Bu Python kurulumunda Tkinter yok." }
$Version = & $Python -c "import ml_master; print(ml_master.__version__)"

if (-not (Test-Path ".venv-build")) { & $Python -m venv .venv-build }
& .\.venv-build\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pyinstaller

if (Test-Path build) { Remove-Item build -Recurse -Force }
if (Test-Path dist)  { Remove-Item dist -Recurse -Force }
pyinstaller packaging\ml_master.spec --noconfirm

# Taşınabilir sürüm
$Zip = "dist\ML-Master-$Version-Windows-portable.zip"
Compress-Archive -Path "dist\ML Master" -DestinationPath $Zip -Force

# Kurulum sihirbazı (Inno Setup 6: https://jrsoftware.org/isinfo.php)
$Iscc = @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe") |
        Where-Object { Test-Path $_ } | Select-Object -First 1
if ($Iscc) {
    & $Iscc "/DAppVersion=$Version" packaging\windows_installer.iss
    Write-Host "Kurulum dosyası: dist\ML-Master-$Version-Windows-Setup.exe"
} else {
    Write-Host "Inno Setup bulunamadı; sadece taşınabilir ZIP üretildi."
}
Write-Host "Hazır: dist\ML Master\ML Master.exe ve $Zip"
