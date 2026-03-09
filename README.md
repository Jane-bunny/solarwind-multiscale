# Solar Wind Multiscale Analysis

### Project Overview

This repository reproduces and extends a master’s thesis analysis of solar wind plasma regimes using data-driven methods. The project investigates the macro-scale and micro-scale structure of the solar wind by combining plasma physics knowledge with modern machine learning techniques.

Solar wind plasma exhibits complex variability shaped by solar magnetic activity, heliospheric transport, and interactions between different solar wind streams. Rather than assuming predefined categories of solar wind types, this project applies unsupervised learning to identify plasma regimes and plasma particle species directly from spacecraft observations.

The analysis is built as a multiscale modelling pipeline consisting of three levels:

- Macro scale: identification of macro-scale plasma regimes using feature-based clustering
- Micro scale: modelling of particle velocity distribution functions to identify particle species
- Dynamics: discovery of governing relationships describing regime evolution based on macro clusters

### Pipelibe Overview

Spacecraft plasma data
        ↓
Feature engineering
        ↓
Macro regime identification (HDBSCAN)
        ↓
Micro particle modelling (GMM)
        ↓
Regime dynamics discovery (SINDy)


### Macro Regime Identification

#### Overview
The macro modelling stage identifies dominant solar wind plasma regimes using an unsupervised clustering approach. Feature vectors describing plasma conditions were constructed from magnetic field, velocity, density, pressure, and derived thermodynamic quantities. These features capture the macroscopic state of the plasma environment.

Clustering was performed using HDBSCAN, which allows the identification of coherent regimes while leaving transitional states unlabeled as noise.

The resulting model identifies:

- 2 dominant plasma regimes
- transitional samples classified as noise (~16%)

This structure suggests that the observed solar wind interval is composed of extended plasma states separated by transitional regions.

#### Observed Plasma Structure
Multiple diagnostic visualizations were used to interpret the clusters:
- PCA projection of feature space
- cluster feature profiles
- velocity–density scatter diagnostics
- beta–velocity scatter diagnostics
- temporal regime segmentation

These diagnostics show that the two clusters differ primarily in:
- plasma density
- plasma pressure
- plasma beta
- normalized velocity structure

The regimes also appear as temporally coherent intervals, suggesting the spacecraft passes through extended plasma regions rather than random fluctuations.

#### Physical Interpretation
The identified regimes are consistent with two major classes of solar wind plasma conditions:

Cluster     Characteristics	                    Possible Regime
Cluster 0   higher density, higher plasma beta  slow solar wind
Cluster 1   lower density, lower beta	        fast solar wind

Noise points occur mainly near regime boundaries and likely correspond to:
- transitional plasma states
- interaction regions between streams
- mixed wind populations

Magnetically Compressed Flow Interpretation

Rather than representing purely distinct solar wind sources, the observed structure may reflect a magnetically compressed interaction region where multiple wind populations coexist.

Such regions can occur near sector-reversal boundaries or stream interaction regions, where faster solar wind overtakes slower wind, producing layered plasma structures.

This interpretation aligns with previous studies of Solar Orbiter observations that report:
- reduced velocity–magnetic-field correlation during magnetic reconfiguration (D’Amicis et al., 2021)
- compressed slow–fast wind transitions in evolving heliospheric flows (Alterman et al., 2025)
- mixed-type solar wind populations in transitional regions (Camporeale et al., 2017)

#### Interpretation Summary

The clustering results suggest that the analyzed interval is not composed of strictly separated solar wind categories, but instead reflects a continuum of plasma states shaped by solar magnetic structure and heliospheric transport processes.

The macro analysis therefore provides a data-driven description of the evolving plasma environment encountered by the spacecraft.

#### Role in the Multiscale Pipeline

The macro clustering stage provides the large-scale plasma context for the subsequent stages of the project:

macro scale → plasma regimes (HDBSCAN)
micro scale → particle distributions (GMM)
dynamics → regime evolution (SINDy)

Identifying these regimes allows later modelling steps to analyze plasma behaviour within physically consistent flow environments.

#### Example diagnostics:
- PCA projection of clustered feature space
- velocity vs density scatter
- plasma beta vs velocity






### Reproducibility

#### Environment Setup

Clone the repository:

git clone <repo-url>
cd solarwind-multiscale

Run the setup script:
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1

#### Activate the Environment
.\.venv\Scripts\Activate.ps1

#### Running Notebooks
python -m jupyter notebook

#### Project Configuration
Project paths are defined in .env:
DATA_DIR=data
ARTIFACTS_DIR=artifacts
NOTEBOOK_DIR=notebooks

These paths are loaded in:
solarwind/config.py

Example usage:
from solarwind.config import DATA_DIR

#### Development Workflow
Code should live in:
solarwind/

Notebooks are used for:
experiments
data exploration
visualisation

Reusable functionality should be moved into the package.

#### Dependencies

The environment can be reproduced using:
pip install -r requirements-lock.txt