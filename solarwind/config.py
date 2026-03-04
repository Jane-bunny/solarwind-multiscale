from pathlib import Path
import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Paths from environment variables
DATA_DIR = PROJECT_ROOT / os.getenv("DATA_DIR", "data")
ARTIFACTS_DIR = PROJECT_ROOT / os.getenv("ARTIFACTS_DIR", "artifacts")
NOTEBOOK_DIR = PROJECT_ROOT / os.getenv("NOTEBOOK_DIR", "notebooks")