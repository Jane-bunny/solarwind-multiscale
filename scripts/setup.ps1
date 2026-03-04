# scripts/setup.ps1
$ErrorActionPreference = "Stop"

# Go to repo root (folder containing this script's parent)
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoRoot

# Create venv if missing
if (!(Test-Path ".\.venv\Scripts\python.exe")) {
    py -3.10 -m venv .venv
}

# Upgrade pip tooling
.\.venv\Scripts\python.exe -m pip install -U pip setuptools wheel

# Install project (editable). If you have dev extras configured, prefer that.
try {
    .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
} catch {
    .\.venv\Scripts\python.exe -m pip install -e .
    .\.venv\Scripts\python.exe -m pip install ipykernel pytest ruff jupyter
}

Write-Host "Setup complete. Interpreter:" -ForegroundColor Green
.\.venv\Scripts\python.exe -c "import sys; print(sys.executable)"