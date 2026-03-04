## Solar Wind Multiscale Analysis

Analysis of solar wind plasma regimes using unsupervised learning and physics-informed feature engineering.

The project explores multiscale structure in solar wind measurements and aims to identify interpretable plasma regimes using clustering and dynamical system discovery methods.

### Project Structure

solarwind-multiscale
│
├── solarwind/          # reusable analysis code
│   ├── config.py       # project paths configuration
│
├── notebooks/          # exploratory analysis
│
├── data/
│   ├── raw/            # original datasets
│   └── processed/      # cleaned datasets
│
├── artifacts/          # generated outputs (figures, models)
│
├── scripts/
│   └── setup.ps1       # environment setup
│
├── pyproject.toml      # project dependencies
├── requirements-lock.txt
├── .env                # project path configuration
└── README.md

### Environment Setup

Clone the repository:

git clone <repo-url>
cd solarwind-multiscale

Run the setup script:
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1

### Activate the Environment
.\.venv\Scripts\Activate.ps1

### Running Notebooks
python -m jupyter notebook

### Project Configuration
Project paths are defined in .env:
DATA_DIR=data
ARTIFACTS_DIR=artifacts
NOTEBOOK_DIR=notebooks

These paths are loaded in:
solarwind/config.py

Example usage:
from solarwind.config import DATA_DIR

### Development Workflow
Code should live in:
solarwind/

Notebooks are used for:
experiments
data exploration
visualisation

Reusable functionality should be moved into the package.

### Dependencies

The environment can be reproduced using:
pip install -r requirements-lock.txt
