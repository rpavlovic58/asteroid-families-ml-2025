#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09_bootstrap_pso.py
Estimate uncertainties of the learned HCM metric parameters via bootstrap
resampling (default: N = 30 cycles). In each cycle, objects are resampled with
replacement from the local bounding-box catalog (e.g., 22,612 objects for
(158) Koronis), and PSO optimizes (w_a, w_e, w_i, d_cutoff) to maximize the
F1 score. Reports means and standard deviations of the parameters, the
scale-invariant ratios w_e/w_a and w_i/w_a, and the F1 score.

Input : box_family_<ID>.txt
Output: bootstrap_res_<ID>.json

Usage:
    python 09_bootstrap_pso.py 158
"""

from functools import partial
import json
import logging
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
import pyswarms as ps
from sklearn.cluster import DBSCAN
from sklearn.metrics import f1_score

# Suppress verbose PySwarms progress logging
logging.getLogger("pyswarms").setLevel(logging.WARNING)

# Mean heliocentric orbital velocity (m/s) in the main belt
V_HELIO = 17500.0


def evaluate_single_particle(params, X, y_true):
    """Evaluate a single parameter vector (particle) in the swarm."""
    w_a, w_e, w_i, d_cutoff = params

    scale_factors = V_HELIO * np.array([np.sqrt(w_a), np.sqrt(w_e), np.sqrt(w_i)])
    X_scaled = X * scale_factors

    scanner = DBSCAN(eps=d_cutoff, min_samples=2, metric='euclidean', n_jobs=1)
    labels = scanner.fit_predict(X_scaled)

    best_f1 = 0.0
    unique_clusters = set(labels) - {-1}
    for cluster_id in unique_clusters:
        y_pred = (labels == cluster_id).astype(int)
        score = f1_score(y_true, y_pred)
        if score > best_f1:
            best_f1 = score

    if best_f1 == 0.0:
        return 1.0
    return 1.0 - best_f1


def evaluate_swarm(swarm, X, y_true):
    """Evaluate an entire swarm generation in parallel across CPU cores."""
    n_particles = swarm.shape[0]
    with mp.Pool() as pool:
        func = partial(evaluate_single_particle, X=X, y_true=y_true)
        costs = pool.map(func, [swarm[i] for i in range(n_particles)])
    return np.array(costs)


def main():
    if len(sys.argv) < 2:
        print("Error: Asteroid family ID not provided.")
        print(f"Usage: python {sys.argv[0]} <family_id>")
        sys.exit(1)

    ast_id = int(sys.argv[1])
    input_filename = f"box_family_{ast_id}.txt"
    print(f"Loading data for family {ast_id} from: {input_filename}")

    columns = ['designation', 'H', 'a', 'e', 'sin_i', 'family_id']
    df_original = pd.read_csv(input_filename, sep=r'\s+', names=columns, comment='#')

    min_bounds = np.array([0.01, 0.5, 0.5, 20.0])
    max_bounds = np.array([5.0, 10.0, 10.0, 200.0])
    bounds = (min_bounds, max_bounds)
    options = {'c1': 1.5, 'c2': 1.5, 'w': 0.7}
    n_bootstraps = 30

    results_params = []
    results_f1 = []

    print(f"\nStarting bootstrap PSO ({n_bootstraps} realizations)...")
    print("This may take several minutes; please wait.\n")

    for b in range(n_bootstraps):
        print(f"--- Bootstrap realization {b + 1}/{n_bootstraps} ---")

        # 1. Draw a bootstrap sample with replacement
        df_boot = df_original.sample(frac=1.0, replace=True)

        X_boot = df_boot[['a', 'e', 'sin_i']].values
        y_true_boot = (df_boot['family_id'] == ast_id).astype(int)

        # 2. Run PSO on the resampled dataset
        optimizer = ps.single.GlobalBestPSO(
            n_particles=20,
            dimensions=4,
            options=options,
            bounds=bounds,
        )

        best_cost, best_params = optimizer.optimize(
            evaluate_swarm,
            iters=20,
            X=X_boot,
            y_true=y_true_boot,
            verbose=False,
        )

        best_f1 = 1.0 - best_cost
        results_params.append(best_params)
        results_f1.append(best_f1)

        print(f"Completed: F1 = {best_f1:.4f} | Parameters: {np.round(best_params, 2)}")

    # 3. Compute summary statistics
    results_params = np.array(results_params)
    results_f1 = np.array(results_f1)

    means = np.mean(results_params, axis=0)
    stds = np.std(results_params, axis=0)
    mean_f1 = np.mean(results_f1)
    std_f1 = np.std(results_f1)

    ratio_e_mean = means[1] / means[0]
    ratio_i_mean = means[2] / means[0]
    d_eff_mean = means[3] * np.sqrt(1.25 / means[0])

    print("\n" + "=" * 55)
    print("FINAL BOOTSTRAP STATISTICAL RESULTS")
    print("=" * 55)
    print(f"Mean F1 score: {mean_f1:.4f} +/- {std_f1:.4f}\n")
    print("Raw unconstrained coefficients (mean +/- 1 sigma):")
    print(f"  w_a = {means[0]:.4f} +/- {stds[0]:.4f}")
    print(f"  w_e = {means[1]:.4f} +/- {stds[1]:.4f}")
    print(f"  w_i = {means[2]:.4f} +/- {stds[2]:.4f}")
    print(f"  d_c = {means[3]:.1f} +/- {stds[3]:.1f} m/s")
    print("\nScale-invariant ratios (at canonical w_a* = 1.25):")
    print(f"  w_e / w_a = {ratio_e_mean:.2f}  (w_e* = {1.25 * ratio_e_mean:.2f})")
    print(f"  w_i / w_a = {ratio_i_mean:.2f}  (w_i* = {1.25 * ratio_i_mean:.2f})")
    print(f"  d_c,eff   = {d_eff_mean:.1f} m/s")
    print("=" * 55)

    pso_data = {
        "best_pso": [
            round(float(means[0]), 4),
            round(float(means[1]), 4),
            round(float(means[2]), 4),
            round(float(means[3]), 1),
        ],
        "target_f1": round(float(mean_f1), 4),
    }

    json_filename = f"bootstrap_res_{ast_id}.json"
    with open(json_filename, "w", encoding="utf-8") as f:
        json.dump(pso_data, f, indent=4)

    print(f"Parameters saved to: {json_filename}")


if __name__ == "__main__":
    start_time = time.perf_counter()
    mp.freeze_support()
    main()

    elapsed_seconds = time.perf_counter() - start_time
    hours, rem = divmod(elapsed_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    formatted_time = f"{int(hours):02d}:{int(minutes):02d}:{seconds:04.1f}"
    print(f"\nTotal execution time: {formatted_time}")
