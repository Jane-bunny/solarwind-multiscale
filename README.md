# Solar Wind Multiscale Analysis

### 1. Project Overview

This repository reproduces and extends a master's thesis investigation of solar wind plasma regimes using data-driven methods. The goal of the project is to understand how large-scale plasma environments, particle populations, kinetic structure, and dynamical interactions organize within a single solar wind interval observed by Solar Orbiter.

Solar wind plasma exhibits complex variability shaped by solar magnetic activity, heliospheric transport, and interactions between different solar wind streams. Rather than assuming predefined categories of solar wind types, this project builds a modular multiscale analysis pipeline that combines preprocessing of selected Solar Orbiter products, unsupervised macro-regime identification, micro-scale modelling of particle populations in velocity distribution functions, kinetic diagnostics relative to the magnetic field, and regime-aware dynamical discovery using SINDy.

The analysis is organized as a multiscale pipeline with the following connected layers:

- Preprocessing: selection and alignment of the raw data products required by the stable analysis workflow
- Macro scale: identification of macro-scale plasma regimes using feature-based clustering
- Micro scale: modelling of particle populations in velocity distribution functions using Gaussian mixture models
- Kinetic scale: pitch-angle, anisotropy, and instability-plane diagnostics
- Dynamics: discovery of regime-aware governing relationships for macro plasma evolution

#### How to Read This Repository

- For a quick understanding:
  Read Sections 1 (Overview), 3 (Key Findings), and 8 (Conclusion)

- For methodological details:
  Read Sections 4–7

- For reproducibility:
  See Section 9

### 2. Pipeline Overview

```text
Raw Solar Orbiter data
        ↓
Preprocessing and alignment
        ↓
Processed analysis dataset
        ↓
Macro regime identification (HDBSCAN)
        ↓
Micro particle modelling (GMM)
        ↓
Kinetic diagnostics (PADs, anisotropy, instability plane)
        ↓
Regime dynamics discovery (SINDy)
```

Each stage of the pipeline examines the solar wind at a different physical scale, allowing the analysis to connect macroscopic plasma regimes, microscopic particle populations, and the dynamical relationships governing their evolution.

### 3. Key Findings

This analysis reveals several consistent structures within the analyzed Solar Orbiter interval:

- **Two coherent plasma sub-regimes are identified using unsupervised clustering.** These regimes differ primarily in density, plasma pressure, plasma beta, and velocity structure, suggesting internally distinct plasma environments within a compressed solar wind interval.
- **Particle populations reorganize during the regime transition.** Gaussian mixture modelling of velocity distribution functions identifies four persistent particle populations, with a sharp redistribution occurring near timestamp ~720 as the plasma regime changes.
- **Kinetic diagnostics show evolving pitch-angle structure and anisotropy.** These signatures indicate changes in particle motion relative to the magnetic field during the transition between plasma states.
- **Dynamical coupling structures differ between regimes.** Regime-aware SINDy analysis reveals that the two plasma states exhibit distinct dynamical interaction patterns between velocity, density, temperature, and magnetic field variables.

Together these results suggest that the analyzed interval contains multiple coherent plasma states embedded within a dynamically evolving solar wind stream, rather than a simple slow–fast solar wind dichotomy.

### 4. Macro Regime Identification

#### Overview
The macro modelling stage identifies the finer macro-scale plasma structure within the analyzed Solar Orbiter interval using an unsupervised clustering approach. Feature vectors describing plasma conditions were constructed from magnetic field, velocity, density, pressure, and derived thermodynamic quantities. These features capture the macroscopic plasma state at each timestep.

Clustering was performed using HDBSCAN, which identifies coherent structure in feature space while leaving transitional samples unlabeled as noise.

The resulting model identifies:
- 2 dominant plasma regimes
- transitional samples classified as noise (~16%)

This structure suggests that the observed interval is composed of extended, internally coherent macro plasma states separated by transitional regions rather than a single homogeneous flow.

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

The cluster separation is most strongly associated with differences in plasma density, plasma pressure, plasma beta, and the structure of the velocity field.

This suggests that the analyzed interval contains coherent plasma sub-regimes embedded within a transitional solar wind environment, rather than two fully distinct source populations.

One plausible interpretation is that the interval samples a **magnetically compressed interaction region** or related state transition, in which multiple plasma populations coexist and reorganize. Such behaviour can occur near stream interaction regions, sector-boundary-like reconfiguration, or other evolving heliospheric structures.

This interpretation is consistent with previous studies reporting:

- reduced velocity–magnetic-field correlation during magnetic reconfiguration (D’Amicis et al., 2021)
- compressed slow–fast wind transitions in evolving heliospheric flows (Alterman et al., 2025)
- mixed-type solar wind populations in transitional regions (Camporeale et al., 2017)

Accordingly, the two HDBSCAN clusters are best treated as **plasma sub-regimes within the analyzed interval**, while the noise points likely mark transitional or mixed states near regime boundaries.

#### Interpretation Summary

The clustering results suggest that the analyzed interval is not best understood as a simple juxtaposition of textbook slow and fast solar wind. Instead, it appears to contain two coherent plasma sub-regimes embedded within a broader flow interval, separated by transitional states.

The macro analysis therefore provides a data-driven description of structured plasma variability across the interval, capturing mesoscale organization in the spacecraft observations and identifying the macro plasma states within which the later layers are interpreted.

#### Role in the Multiscale Pipeline

The macro clustering stage identifies the macro plasma states that structure the subsequent stages of the project:

- macro scale → plasma regimes (HDBSCAN)
- micro scale → particle populations (GMM)
- kinetics    → pitch-angle structure (PAD analysis)
- dynamics    → regime-specific evolution (SINDy)

Identifying these regimes allows later modelling steps to analyze particle structure, kinetic signatures, and plasma evolution within more internally consistent plasma states.

#### Example diagnostics:
- PCA projection of clustered feature space
- velocity vs density scatter
- plasma beta vs velocity
- temporal regime labels
- standardized cluster feature profiles

### 5. Micro Population Structure (GMM)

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

This behaviour suggests that this population is associated primarily with the denser pre-transition macro state identified in the clustering stage, acting as a background flow component that weakens as the large-scale plasma state changes.

##### Component 1 — Intermediate Population

Component 1 exhibits intermediate velocities and maintains a moderate mixture weight throughout much of the time series.

Its population decreases sharply during the regime transition, indicating sensitivity to changing plasma conditions.

This behaviour suggests that Component 1 represents a transitional particle population, responsive to changes in the large-scale plasma state without dominating the energetic dynamics of the system.

##### Component 2 — Fast Population

Component 2 is initially a minor population but becomes significantly more prominent after the regime transition.

Following the transition, both its mixture weight and velocity magnitude increase noticeably, suggesting a shift toward a faster-moving plasma population.

This behaviour aligns well with the macro regime change toward lower density and higher velocity plasma conditions. Component 2 therefore appears to represent a fast-moving particle population associated with the post-transition macro state.

##### Component 3 — Persistent Energetic Population

Component 3 remains present throughout the interval with relatively stable mixture weight.

Its velocity magnitude is consistently among the highest across the four components, indicating a dynamically active population.

Unlike Components 0 and 1, it does not collapse during the regime transition, suggesting that this population remains active across both plasma regimes.

This persistence suggests that Component 3 represents a high-energy particle population that contributes to energy transport throughout the interval, remaining active across both macro states.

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

This correspondence suggests that particle populations reorganize in response to changes in the large-scale plasma environment.

The macro clustering therefore provides the plasma-state context, while the micro analysis reveals how the underlying particle populations reorganize within those states.

#### Physical Interpretation

The observed behaviour is consistent with a slow-to-fast solar wind transition, potentially associated with a compressed interaction region where faster solar wind overtakes slower plasma.

Such regions are known to produce:
- velocity increases
- density drops
- redistribution of particle populations
- magnetic structure reconfiguration

The micro population shifts observed here therefore appear to reflect particle-level responses to changes in the macro plasma state identified earlier in the pipeline.

#### Role in the Multiscale Pipeline

Together with the macro clustering results, the micro modelling stage forms the second layer of the multiscale pipeline:

- macro scale → plasma regimes (HDBSCAN)
- micro scale → particle populations (GMM)
- dynamics → regime evolution (SINDy)

The micro analysis provides a particle-level view of the plasma structure, showing how macro plasma-state transitions reorganize the underlying populations and preparing the link to the kinetic and dynamical layers.

### 6. Plasma Kinetics

#### Overview

Beyond bulk plasma regimes and particle population modelling, the project also examines kinetic signatures of particle motion relative to the magnetic field. These diagnostics provide the physics-informed bridge between the macro plasma states and the evolving particle populations.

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

- macro scale → plasma regimes (HDBSCAN)
- micro scale → particle populations (GMM)
- kinetic scale → pitch-angle and anisotropy diagnostics
- dynamics → regime evolution (SINDy)

By examining particle motion relative to the magnetic field, this layer helps connect the statistical particle populations identified by the GMM model with the macro plasma states detected at the larger scale.

### 7. Regime Dynamics Discovery (SINDy)

#### Overview

The final stage of the multiscale pipeline investigates how plasma variables evolve dynamically within the regimes identified by the macro clustering stage. In other words, it asks whether the macro plasma states differ not only in their properties, but also in how those properties evolve.

To explore these relationships, the project applies Sparse Identification of Nonlinear Dynamics (SINDy). This method seeks to discover compact dynamical systems that describe the temporal evolution of observed variables directly from data.

Rather than fitting a single dynamical model across the entire interval, the analysis uses regime-aware SINDy fitting. Contiguous time segments belonging to the same HDBSCAN regime are identified, and separate dynamical systems are fitted within each segment. This approach allows the analysis to examine how plasma evolution differs between the macro plasma states identified earlier in the pipeline.

The dynamical state vector includes the following plasma variables:

- velocity components: v_r, v_t, v_n
- plasma density: n
- temperature anisotropy: T_parallel, T_perp
- magnetic field components: B_r, B_t, B_n

These variables represent the key macroscopic properties of the solar wind plasma observed by the spacecraft.

#### Model Structure

The SINDy models are constructed using a first-degree polynomial library, corresponding to a linear dynamical system: `dX/dt = A * X + b`

A represents linear coupling coefficients between variables.

A linear library was selected for two reasons:

- Validation-based model selection in the original thesis indicated that a first-degree polynomial library produced the most stable and interpretable models.
- Quadratic libraries produced excessively dense models for the available segment lengths, indicating that higher-order nonlinear terms were not well constrained by the data.

The resulting linear models should therefore be interpreted as local dynamical approximations describing how plasma variables influence one another within coherent plasma states.

#### Regime-Aware Segmentation

Using the macro clustering results, the time series was divided into contiguous regime segments. Only segments fully contained within a single regime were used for SINDy fitting.

Across the analyzed interval:
- multiple segments were identified for each regime
- segment lengths ranged from ~25 to ~100 timesteps
- noise points near regime boundaries were excluded

This segmentation ensures that each dynamical model is fitted within a physically consistent plasma environment, avoiding transitions between regimes that could obscure the governing relationships.

#### Dynamical Coupling Structure

To compare the dynamical behaviour of the two regimes, the analysis evaluates how frequently each variable appears in the discovered equations across segments.

For each regime, a coefficient support frequency matrix is computed. Each entry represents the fraction of segments in which a particular variable influences the time derivative of another variable.

These matrices reveal robust dynamical coupling patterns across segments.

##### Regime 0

The first regime exhibits a comparatively structured coupling pattern:
- velocity components tend to evolve primarily along their own directions
- density evolution frequently couples with velocity and magnetic field components
- magnetic field evolution reflects the expected coupling with plasma flow variables

Overall, the dynamical structure suggests a relatively coherent plasma state, where evolution is influenced by directional flow and magnetic structure but does not exhibit extremely broad cross-variable coupling.

##### Regime 1

The second regime displays a noticeably more interconnected dynamical structure:
- velocity evolution frequently depends on multiple velocity and magnetic field components
- thermodynamic variables (T_parallel, T_perp) appear more frequently in velocity and magnetic equations
- magnetic field evolution shows stronger coupling with plasma variables

These patterns indicate a more dynamically mixed plasma environment, with stronger interactions between velocity, thermodynamic, and magnetic degrees of freedom.

#### Regime Difference Analysis

To highlight the dynamical distinctions between regimes, a support-frequency difference heatmap was computed:

Support Difference = frequency(Regime 0) - frequency(Regime 1)

Positive values indicate couplings more common in Regime 0, while negative values indicate couplings more common in Regime 1.

This visualization reveals systematic differences in the coupling structure of the plasma variables, confirming that the regimes identified through clustering also correspond to distinct dynamical interaction patterns.

In particular, the analysis shows:
- stronger directional magnetic-velocity coupling in Regime 0
- broader cross-variable interactions in Regime 1
- different roles of density and temperature variables in the two regimes

#### Physical Interpretation

The dynamical analysis supports and extends the interpretation developed in the macro and micro stages of the pipeline.

Rather than representing two completely distinct solar wind source populations, the analyzed interval appears to contain two coherent plasma sub-regimes embedded within a compressed and evolving solar wind stream.

The SINDy results suggest that these sub-regimes differ not only in their plasma parameters but also in how the plasma evolves dynamically.

Specifically:

- Regime 0 exhibits a more structured and directionally organized dynamical behaviour.
- Regime 1 shows stronger multi-variable coupling consistent with a more dynamically mixed plasma environment.

Such behaviour is consistent with solar wind environments where compression, magnetic restructuring, and stream interactions modify the plasma dynamics, producing internally distinct plasma states within a single evolving flow.

#### Role in the Multiscale Pipeline

The dynamics stage completes the multiscale modelling pipeline:

- macro scale → plasma regimes (HDBSCAN)
- micro scale → particle populations (GMM)
- kinetic scale → pitch-angle and anisotropy diagnostics
- dynamics → regime-specific evolution (SINDy)

While the macro clustering identifies coherent plasma states and the micro modelling reveals the underlying particle populations, the SINDy analysis closes the multiscale loop by uncovering how the plasma variables interact and evolve within those states.

### 8. Short Conclusion

Together, these layers provide a coherent multiscale picture of the solar wind interval observed by the spacecraft. The macro clustering identifies structured macro plasma states, the micro modelling shows how particle populations reorganize within those states, the kinetic diagnostics characterize particle motion relative to the magnetic field, and the SINDy analysis reveals how the plasma evolves dynamically within each regime.

Taken together, the project demonstrates a connected, physics-informed interpretation of the interval rather than a set of isolated machine-learning results. It suggests that the observed data contain internally structured and dynamically distinct plasma sub-regimes embedded within a broader evolving solar wind flow, illustrating how data-driven methods and plasma diagnostics can be combined to uncover physically meaningful structure in heliospheric systems.

### 9. Reproducibility

#### Environment Setup

Clone the repository:

```bash
git clone <repo-url>
cd solarwind-multiscale
```

Run the setup script:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

This is the recommended setup path for normal project use.

#### Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

#### Running Notebooks

```bash
python -m jupyter notebook
```

Most downstream notebooks start from the processed HDF5 dataset. The raw-to-processed preprocessing layer is available when the processed dataset needs to be rebuilt from the selected CDF inputs.

#### Project Configuration

Project paths are defined in .env:

```dotenv
DATA_DIR=data
ARTIFACTS_DIR=artifacts
NOTEBOOK_DIR=notebooks
```

These paths are loaded in:

`solarwind/config.py`

Example usage:

```python
from solarwind.config import DATA_DIR
```

#### Development Workflow
Code should live in:

```text
solarwind/
```

Notebooks are used for:

- experiments
- data exploration
- visualisation

Reusable functionality should be moved into the package.

#### Dependencies

The environment can be reproduced using:

```bash
pip install -r requirements-lock.txt
```

This lockfile-based installation is intended as a reproducibility fallback when the setup script is not used.

The current downstream research modules operate on a processed subset of the Solar Orbiter data rather than the full raw archive. This stable processed-data path retains only the raw products required by the active module pipeline: VDF, energy flux, ground moments, and magnetic burst data. Additional raw products explored during the thesis remain outside the current package-level workflow.

The preprocessing module provides the necessary logic to reconstruct this processed dataset from the required raw inputs.

### 10. Repository Structure

```text
solarwind-multiscale/
|-- artifacts/
|-- data/
|-- notebooks/
|-- scripts/
|-- solarwind/
|   |-- dynamics/
|   |-- io/
|   |-- kinetics/
|   |-- macro/
|   |-- micro/
|   |-- pipeline/
|   `-- preprocessing/
|-- tests/
|-- .env
|-- pyproject.toml
|-- README.md
`-- requirements-lock.txt
```

- `artifacts/`: saved models and intermediate outputs.
- `data/`: local raw and processed data files used by the project.
- `notebooks/`: testing and review notebooks for each analysis layer.
- `scripts/`: project setup utilities.
- `solarwind/`: reusable package code.
- `solarwind/dynamics/`: state construction, SINDy fitting, and regime-aware dynamics.
- `solarwind/io/`: HDF5 loading and shared data containers.
- `solarwind/kinetics/`: PAD plotting and lightweight kinetic diagnostics.
- `solarwind/macro/`: feature engineering, clustering, and macro diagnostics.
- `solarwind/micro/`: VDF modelling, inspection, and interpretation.
- `solarwind/pipeline/`: higher-level pipeline orchestration helpers.
- `solarwind/preprocessing/`: raw-CDF selection, alignment, and processed HDF5 creation.
- `tests/`: focused unit tests for deterministic module logic.
- `.env`: local path configuration.
- `pyproject.toml`: project packaging and tool configuration.
- `requirements-lock.txt`: pinned Python dependencies.
