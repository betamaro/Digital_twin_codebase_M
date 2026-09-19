$WorkspaceDir = "D:\Coding\Hackathon\Model\Hackathon\Hackathon"
$CacheDir = Join-Path $WorkspaceDir ".cache"
$PipCacheDir = Join-Path $CacheDir "pip"
$TempDir = Join-Path $CacheDir "temp"
$VenvDir = Join-Path $WorkspaceDir ".venv"

# Create directories on D: Drive
if (-not (Test-Path $PipCacheDir)) { New-Item -ItemType Directory -Force -Path $PipCacheDir | Out-Null }
if (-not (Test-Path $TempDir)) { New-Item -ItemType Directory -Force -Path $TempDir | Out-Null }

# Set environment variables for D: drive
$env:PIP_CACHE_DIR = $PipCacheDir
$env:TMP = $TempDir
$env:TEMP = $TempDir
$env:PYTHONPYCACHEPREFIX = Join-Path $CacheDir "pycache"
$env:HF_HOME = Join-Path $CacheDir "huggingface"
$env:TORCH_HOME = Join-Path $CacheDir "torch"

Write-Host "[OK] Environment variables set to D: Drive." -ForegroundColor Green

# Create venv if not exists
if (-not (Test-Path $VenvDir)) {
    Write-Host "[+] Creating virtual environment on D: Drive..." -ForegroundColor Cyan
    python -m venv $VenvDir
}

$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"
$ReqFile = Join-Path $WorkspaceDir "requirements.txt"

Write-Host "[+] Installing dependencies into .venv..." -ForegroundColor Cyan
& $VenvPip install --cache-dir $PipCacheDir -r $ReqFile

Write-Host "[OK] Setup completed successfully." -ForegroundColor Green
