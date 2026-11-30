# Supervised Machine Learning Classification of Asteroid Families (2025 AFP Catalog)

This repository contains the complete Python pipeline accompanying the paper:

> **Classification of asteroid families with supervised machine learning on the 2025 catalog of proper elements**  
> D. Vujičić & R. Pavlović  
> *Astronomy & Astrophysics* (2026)

The pipeline implements:
1. **Part I (`01`–`05`):** Ingestion and dynamical quality filtering of the January 2025 synthetic proper elements catalog from the Asteroid Families Portal (AFP; 1,307,229 objects), multi-class supervised classification across 79 reference families and a balanced background sample using $(a, e, \sin i, g, s, H)$, five-fold cross-validation and probability calibration analysis, attribution of background asteroids, and an automated density-based search for candidate new families with compactness and Yarkovsky V-shape vetting.
2. **Part II (`06`–`10`):** Local anisotropic single-stage Hierarchical Clustering Method (HCM) metric optimization via Particle Swarm Optimization (PSO), Monte Carlo plateau mapping, bootstrap uncertainty estimation, and comparison plotting (applied in Section 6.1 of the paper to the `(158) Koronis` family).

---

## Repository Contents

### Part I — Multi-Class Family Classification & New Family Search

| Script | Description | Key Outputs |
| :--- | :--- | :--- |
| `01_load_catalog.py` | Parses the AFP numbered, multi-opposition, and single-opposition proper-element catalogs (`.pro.txt`), uncertainty files (`.sig`), and reference family lists (`afp.fam.members.txt`, `afp.fam.summary.txt`). Applies the dynamical quality filter ($T_{\mathrm{Lyap}} \ge 20\,\mathrm{kyr}$, $\sigma_a \le 10^{-3}\,\mathrm{au}$, $\sigma_e \le 10^{-2}$, $\sigma_{\sin i} \le 10^{-2}$). | `catalog_ml.parquet`, `members.parquet`, `summary.parquet` |
| `02_train_models.py` | Builds the balanced 80-class training pool (79 families with $\ge 50$ high-quality members + equal-sized background sample, 455,954 objects total), performs an 80:20 stratified split, and benchmarks KNN, Random Forest, and XGBoost classifiers. | `train_pool.parquet`, `rf.pkl`, `xgb.pkl`, `scaler.pkl`, `per_family_metrics.csv`, `X_tr/X_te/y_tr/y_te.npy` |
| `03_cross_validation.py` | Runs five-fold stratified cross-validation of the Random Forest classifier and evaluates out-of-fold probability calibration (reliability diagram, Expected Calibration Error, and precision–coverage trade-off). | `cv_fold{0..4}.npz`, `calibration.png` |
| `04_attribution.py` | Applies the trained Random Forest model to all 841,795 high-quality unclassified background asteroids in memory-safe chunks, exports candidate family members at $p \ge 0.90$, and generates belt overview figures. | `bg_predictions.parquet`, `family_candidates_p90.csv`, `families_overview.png`, `new_candidates.png` |
| `05_new_families.py` | Searches the residual background ($p < 0.50$) with DBSCAN ($\varepsilon = 55\,\mathrm{m\,s^{-1}}$, `min_samples=30`) in local Cartesian Zappalà velocity coordinates across the inner, middle, and outer belt, and applies the three-stage vetting cascade (novelty $d_{\min} > 150\,\mathrm{m\,s^{-1}}$, compactness $\delta v_{90} < 250\,\mathrm{m\,s^{-1}}$, and Yarkovsky V-shape Spearman $\rho > 0.10$). | `clusters_raw.parquet`, `cluster_stats_full.parquet`, `new_family_candidates_summary.csv`, `new_family_candidates_members.csv`, `new_family_candidates.png` |

### Part II — Anisotropic Single-Stage HCM Metric Optimization (Section 6.1)

| Script | Description | Key Outputs |
| :--- | :--- | :--- |
| `06_extract_box.py` | Extracts all high-quality objects within an expanded orbital bounding box around a specified target family (default margins: $\Delta a = \pm 0.03\,\mathrm{au}$, $\Delta e = \Delta \sin i = \pm 0.02$). For `(158) Koronis`, this produces 22,612 objects (10,603 AFP reference members and 12,009 local background objects). | `box_family_<ID>.txt` |
| `07_checkHCMmetric_pso.py` | Uses parallel Particle Swarm Optimization (PSO) to find generalized Zappalà weights $(w_a, w_e, w_i)$ and cutoff velocity $d_c$ maximizing the $F_1$ score of single-linkage clustering against the target family membership, and reports the scale-invariant ratios $w_e/w_a$, $w_i/w_a$, and $d_{c,\mathrm{eff}}$. | `pso_results_<ID>.json` |
| `08_map_plateau.py` | Explores the high-$F_1$ parameter plateau around the PSO optimum via 10,000 multiplicative Gaussian Monte Carlo perturbations ($\sigma = 15\%$). | Console summary of plateau bounds |
| `09_bootstrap_pso.py` | Performs 30 bootstrap resamplings with replacement over the local bounding-box catalog and runs PSO on each realization to quantify parameter uncertainties and mean $F_1$ stability. | `bootstrap_res_<ID>.json` |
| `10_plot_learned_metric.py` | Reconstructs the target family using the bootstrapped anisotropic HCM metric and produces a four-panel comparison figure in the $(a_p, e_p)$ and $(a_p, \sin i_p)$ planes. | `learned_metric_<ID>.png` |

---

## Input Data

Download the January 2025 synthetic proper elements catalog and family membership tables from the **Asteroid Families Portal (AFP)** ([http://asteroids.matf.bg.ac.rs/fam/](http://asteroids.matf.bg.ac.rs/fam/)) and place the following eight files in the working directory before running `01_load_catalog.py`:

* `afp.num.pro.txt`, `afp.num.sig` (numbered asteroids)
* `afp.mult.pro.txt`, `afp.mult.sig` (multi-opposition asteroids)
* `afp.sing.pro.txt`, `afp.sing.sig` (single-opposition asteroids)
* `afp.fam.members.txt` (reference family memberships)
* `afp.fam.summary.txt` (reference family summary)

The final probabilistic membership catalog and candidate family lists produced in this study are archived publicly at the **CDS / VizieR** database.

---

## Installation

Python 3.10+ is recommended. Install all required packages with:

```bash
pip install -r requirements.txt
```

---

## Running the Pipeline

### 1. Classification, Calibration, Attribution, and New Family Search

Run scripts `01` through `05` sequentially in the directory containing the AFP input files:

```bash
python 01_load_catalog.py
python 02_train_models.py
python 03_cross_validation.py
python 04_attribution.py
python 05_new_families.py
```

### 2. Anisotropic HCM Metric Experiment (e.g., `(158) Koronis`)

Once `catalog_ml.parquet` has been created by `01_load_catalog.py`, run scripts `06` through `10` passing the target family's lowest-numbered asteroid ID (e.g., `158` for Koronis):

```bash
python 06_extract_box.py 158
python 07_checkHCMmetric_pso.py 158
python 08_map_plateau.py 158
python 09_bootstrap_pso.py 158
python 10_plot_learned_metric.py 158
```

> **Note on runtime:** Scripts `07`, `08`, and `09` use Python `multiprocessing.Pool` to parallelize DBSCAN evaluations across all available CPU cores. On a multi-core workstation, `09_bootstrap_pso.py` (30 bootstrap cycles) and `08_map_plateau.py` (10,000 Monte Carlo evaluations) may take several minutes to complete depending on family size.

---

## Citation

If you use this code or the associated catalogs in your research, please cite:

```bibtex
@article{Vujicic2026,
  author  = {{Vuji{\v{c}}i{\'c}}, D. and {Pavlovi{\'c}}, R.},
  title   = {Classification of asteroid families with supervised machine learning on the 2025 catalog of proper elements},
  journal = {Astronomy \& Astrophysics},
  year    = {2026}
}
```

---

## License

This project is released under the MIT License — see the [LICENSE](LICENSE) file for details.

## Contact

* **R. Pavlović** — Institute of Physics Belgrade (`rpavlovic@aob.rs`)
* **D. Vujičić** — Faculty of Technical Sciences Čačak, University of Kragujevac (`dejan.vujicic@ftn.kg.ac.rs`)
