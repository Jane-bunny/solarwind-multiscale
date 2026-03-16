# Solar Wind Multiscale Analysis

### 1. Project Overview

This repository reproduces and extends a master’s thesis analysis of solar wind plasma regimes using data-driven methods. The project investigates the macro-scale and micro-scale structure of the solar wind by combining plasma physics knowledge with modern machine learning techniques.

Solar wind plasma exhibits complex variability shaped by solar magnetic activity, heliospheric transport, and interactions between different solar wind streams. Rather than assuming predefined categories of solar wind types, this project applies unsupervised learning to identify plasma regimes and plasma particle species directly from spacecraft observations.

The analysis is built as a multiscale modelling pipeline consisting of three levels:

- Macro scale: identification of macro-scale plasma regimes using feature-based clustering
- Micro scale: modelling of particle velocity distribution functions to identify particle species
- Dynamics: discovery of governing relationships describing regime evolution based on macro clusters

### 2. Pipeline Overview

Spacecraft plasma data
        ↓
Feature engineering
        ↓
Macro regime identification (HDBSCAN)
        ↓
Micro particle modelling (GMM)
        ↓
Kinetic diagnostics (PADs, anisotropy, instability plane)
        ↓
Regime dynamics discovery (SINDy)

### 3. Macro Regime Identification

#### Overview
The macro modelling stage identifies dominant plasma regimes within the analyzed Solar Orbiter interval using an unsupervised clustering approach. Feature vectors describing plasma conditions were constructed from magnetic field, velocity, density, pressure, and derived thermodynamic quantities. These features capture the macroscopic plasma state at each timestep.

Clustering was performed using HDBSCAN, which identifies coherent structure in feature space while leaving transitional samples unlabeled as noise.

The resulting model identifies:
- 2 dominant plasma regimes
- transitional samples classified as noise (~16%)

This structure suggests that the observed interval is composed of extended, internally coherent plasma states separated by transitional regions rather than a single homogeneous flow.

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
- magnetic and thermodynamic balance

The temporal label evolution shows that these regimes occur in coherent intervals, with noise points concentrated near boundaries and short mixed phases. This suggests that the spacecraft traverses structured plasma regions rather than observing random pointwise fluctuations.

#### Physical Interpretation
The identified regimes are not interpreted here as a simple textbook separation between canonical slow and fast solar wind. Although large-scale solar wind is often described using that framework, the present interval spans a relatively narrow velocity range and instead appears to capture structured variability within a compressed and evolving flow region.

The cluster separation is more strongly associated with differences in, plasma density, plasma pressure, plasma beta, normalized velocity structure.

This suggests that the analyzed interval contains coherent plasma sub-regimes embedded within a transitional solar wind environment, rather than two fully distinct source populations.

One plausible interpretation is that the interval samples a **magnetically compressed interaction region** or related state transition, in which multiple plasma populations coexist and reorganize. Such behaviour can occur near stream interaction regions, sector-boundary-like reconfiguration, or other evolving heliospheric structures.

This interpretation is consistent with previous studies reporting:

- reduced velocity–magnetic-field correlation during magnetic reconfiguration (D’Amicis et al., 2021)
- compressed slow–fast wind transitions in evolving heliospheric flows (Alterman et al., 2025)
- mixed-type solar wind populations in transitional regions (Camporeale et al., 2017)

Accordingly, the two HDBSCAN clusters are best treated as **plasma sub-regimes within the analyzed interval**, while the noise points likely mark transitional or mixed states near regime boundaries.

#### Interpretation Summary

The clustering results suggest that the analyzed interval is not best understood as a simple juxtaposition of textbook slow and fast solar wind. Instead, it appears to contain two coherent plasma sub-regimes embedded within a broader flow interval, separated by transitional states.

The macro analysis therefore provides a data-driven description of structured plasma variability across the interval, capturing mesoscale organization in the spacecraft observations.

#### Role in the Multiscale Pipeline

The macro clustering stage provides the large-scale plasma context for the subsequent stages of the project:

macro scale → plasma regimes (HDBSCAN)
micro scale → particle populations (GMM)
kinetics    → pitch-angle structure (PAD analysis)
dynamics    → regime-specific evolution (SINDy)

Identifying these regimes allows later modelling steps to analyze particle structure and plasma evolution within more internally consistent flow environments.

#### Example diagnostics:
- PCA projection of clustered feature space
- velocity vs density scatter
- plasma beta vs velocity
- temporal regime labels
- standardized cluster feature profiles

### 4. Micro Population Structure (GMM)

#### Overview

The micro modelling stage analyses the particle velocity distribution functions (VDFs) to identify distinct particle populations within the solar wind plasma.

Gaussian Mixture Models (GMM) were applied to the velocity-space distributions at each timestamp. Each fitted model decomposes the particle population into a small number of components representing distinct dynamical sub-populations.

Because mixture components can change order between timestamps, a temporal alignment procedure was applied to track consistent components over time.

The resulting model identifies:
- 4 persistent particle populations
- evolving mixture weights across time
- coherent velocity structures for each population

These components represent the microscopic structure of the plasma, complementing the macroscopic regimes identified in the macro clustering stage.

#### Observed Micro Structure

Several diagnostics were used to interpret the component evolution:
- component velocity centroid evolution
- mixture weight evolution
- component covariance evolution
- relationships between component weights and plasma parameters

These diagnostics reveal a stable multi-population plasma structure punctuated by a major dynamical transition.

#### Population Behaviour
##### Component 0 — Slow Background Population

Component 0 represents one of the slower plasma populations in the velocity distribution.

Before the major transition, it maintains a relatively stable weight around ~0.30 and exhibits moderate velocity magnitudes compared to the other components.

However, after the transition near timestamp ~720, its population drops significantly and remains weak for the remainder of the interval.

This behaviour suggests that this population is associated primarily with the slow-wind dominated regime identified in the macro clustering stage.

Rather than driving dynamical changes, this population appears to represent a background flow component that weakens when the plasma environment shifts to faster flow conditions.

##### Component 1 — Intermediate Population

Component 1 exhibits intermediate velocities and maintains a moderate mixture weight throughout much of the time series.

Its population decreases sharply during the regime transition, indicating sensitivity to changing plasma conditions.

This behaviour suggests that Component 1 represents a transitional particle population, responsive to changes in the large-scale plasma state but not dominating the energetic dynamics of the system.

Such populations may represent particles partially coupled to evolving magnetic structures or thermal gradients within the flow.

##### Component 2 — Fast Population

Component 2 is initially a minor population but becomes significantly more prominent after the regime transition.

Following the transition, both its mixture weight and velocity magnitude increase noticeably, suggesting a shift toward a faster-moving plasma population.

This behaviour aligns well with the macro regime change toward lower density and higher velocity plasma conditions, which are characteristic of fast solar wind streams.

Component 2 therefore appears to represent a fast-moving particle population associated with the post-transition regime.

##### Component 3 — Persistent Energetic Population

Component 3 remains present throughout the interval with relatively stable mixture weight.

Its velocity magnitude is consistently among the highest across the four components, indicating a dynamically active population.

Unlike Components 0 and 1, it does not collapse during the regime transition, suggesting that this population remains active across both plasma regimes.

This persistence suggests that Component 3 represents a high-energy particle population that contributes to energy transport throughout the interval.

#### Regime Transition

One of the most striking features of the micro analysis is a sharp redistribution of particle populations near timestamp ~720.

At this point:
- Component 0 collapses in population
- Component 1 decreases strongly
- Component 2 becomes dominant
- Component 3 remains active

Simultaneously, several macroscopic plasma variables change:
- plasma density drops
- temperature increases
- solar wind velocity increases

These simultaneous changes indicate that the spacecraft transitions between two distinct solar wind regimes, consistent with the macro clustering results.

#### Connection to Macro Regimes

The micro population behaviour aligns closely with the macro clustering results.

Before the transition:
- plasma density is relatively high
- slow-wind conditions dominate
- Components 0, 1, and 3 share comparable weights

After the transition:
- plasma density decreases
- velocity increases
- Component 2 becomes dominant

This correspondence suggests that the micro particle populations reorganize as the large-scale plasma regime changes.

The macro clustering therefore provides the environmental context, while the micro analysis reveals how the underlying particle populations evolve within those environments.

#### Physical Interpretation

The observed behaviour is consistent with a slow-to-fast solar wind transition, potentially associated with a compressed interaction region where faster solar wind overtakes slower plasma.

Such regions are known to produce:
- velocity increases
- density drops
- redistribution of particle populations
- magnetic structure reconfiguration

The micro population shifts observed here therefore appear to reflect particle-level responses to large-scale solar wind dynamics.

#### Role in the Multiscale Pipeline

Together with the macro clustering results, the micro modelling stage forms the second layer of the multiscale pipeline:

macro scale → plasma regimes (HDBSCAN)
micro scale → particle populations (GMM)
dynamics → regime evolution (SINDy)

The micro analysis provides a particle-level view of the plasma structure, enabling later dynamical modelling to examine how these populations evolve and interact over time.

### 5. Plasma Kinetics

#### Overview

Beyond bulk plasma regimes and particle population modelling, the project also examines kinetic signatures of particle motion relative to the magnetic field. These diagnostics help interpret how particle distributions evolve within the large-scale plasma environment.

Pitch-angle distributions (PADs) provide an energy-resolved view of particle velocities relative to the magnetic field direction. Combined with temperature and pressure anisotropy diagnostics, they offer insight into the kinetic structure of the solar wind plasma.

#### Observed Kinetic Structure

Energy-resolved PAD diagnostics reveal how particle motion changes over time relative to the magnetic field. In particular, the analysis highlights:
- evolving pitch-angle structures at intermediate energy ranges
- transitions between more perpendicular and more field-aligned particle motion
- anisotropy variations associated with changes in plasma conditions

Temperature and pressure anisotropy diagnostics further show that the plasma remains mostly near isotropic conditions while occasionally approaching known instability boundaries.

#### Physical Interpretation

The kinetic diagnostics suggest that particle motion evolves alongside the large-scale plasma environment. Periods of plasma regime transition are accompanied by changes in anisotropy and pitch-angle structure, consistent with magnetically mediated particle transport and wave–particle interactions.

These observations are consistent with solar wind behaviour in which particle distributions evolve under the combined influence of expansion, compression, and magnetic-field-guided dynamics.

#### Role in the Multiscale Pipeline

The kinetic diagnostics provide a bridge between the micro and macro layers of the analysis:

macro scale → plasma regimes (HDBSCAN)
micro scale → particle populations (GMM)
kinetic scale → pitch-angle and anisotropy diagnostics
dynamics → regime evolution (SINDy)

By examining particle motion relative to the magnetic field, this layer helps connect the statistical particle populations identified by the GMM model with the evolving plasma regimes detected at the macro scale.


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