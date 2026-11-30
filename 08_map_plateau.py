#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08_map_plateau.py
Map the high-F1 parameter plateau around the best PSO solution via Monte Carlo
sampling. Generates N_SAMPLES (default: 10,000) random Gaussian perturbations
(sigma = 15%) around the optimal metric parameters (w_a, w_e, w_i, d_cutoff),
evaluates each parameter vector in parallel, and identifies the range of
parameters sustaining F1 >= target_f1.

Input : box_family_<ID>.txt, pso_results_<ID>.json
Usage : python 08_map_plateau.py 158
"""

from functools import partial
import json
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import f1_score
from tqdm import tqdm

# Mean heliocentric orbital velocity (m/s) in the main belt
V_HELIO = 17500.0


def evaluate_params(params, X, y_true):
    """Evaluate F1 score for a single candidate metric parameter vector."""
    w_a, w_e, w_i, d_cutoff = params

    # Reject non-positive parameter values
    if w_a <= 0 or w_e <= 0 or w_i <= 0 or d_cutoff <= 0:
        return 0.0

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

    return best_f1


def main():
    if len(sys.argv) < 2:
        print("Error: Asteroid family ID not provided.")
        print(f"Usage: python {sys.argv[0]} <family_id>")
        sys.exit(1)

    ast_id = int(sys.argv[1])
    json_filename = f"pso_results_{ast_id}.json"
    input_filename = f"box_family_{ast_id}.txt"
    print(f"Loading data for family {ast_id} from: {input_filename}")

    columns = ['designation', 'H', 'a', 'e', 'sin_i', 'family_id']
    df = pd.read_csv(input_filename, sep=r'\s+', names=columns, comment='#')

    X = df[['a', 'e', 'sin_i']].values
    y_true = (df['family_id'] == ast_id).astype(int)

    try:
        with open(json_filename, "r", encoding="utf-8") as f:
            pso_data = json.load(f)

        best_pso = np.array(pso_data["best_pso"])
        target_f1 = float(pso_data["target_f1"])

        print(f"Loaded PSO parameters for family {ast_id}:")
        print(f"  best_pso  = {best_pso}")
        print(f"  target_f1 = {target_f1}")

    except FileNotFoundError:
        print(
            f"Error: File '{json_filename}' not found. "
            "Please verify that 07_checkHCMmetric_pso.py completed successfully."
        )
        sys.exit(1)

    n_samples = 10000
    print(f"\nGenerating {n_samples} Monte Carlo samples around the optimum...")

    # Multiplicative Gaussian perturbation (standard deviation = 15% of nominal value)
    noise = np.random.normal(loc=0.0, scale=0.15, size=(n_samples, 4))
    samples = best_pso * (1.0 + noise)

    print("Evaluating samples in parallel across all CPU cores...")
    with mp.Pool() as pool:
        func = partial(evaluate_params, X=X, y_true=y_true)
        param_list = [samples[i] for i in range(n_samples)]
        f1_scores = list(tqdm(
            pool.imap(func, param_list),
            total=n_samples,
            desc="Evaluating parameters",
        ))

    f1_scores = np.array(f1_scores)
    plateau_mask = f1_scores >= target_f1
    plateau_samples = samples[plateau_mask]

    print("\n" + "=" * 55)
    print(f"PLATEAU ANALYSIS (F1 >= {target_f1})")
    print("=" * 55)
    print(f"Out of {n_samples} samples, {len(plateau_samples)} lie on the peak plateau.")

    if len(plateau_samples) > 0:
        print("\nPARAMETER RANGES ON THE PLATEAU (Min - Max):")
        print(f"  w_a: [{plateau_samples[:, 0].min():.4f} - {plateau_samples[:, 0].max():.4f}] (Center: {best_pso[0]:.4f})")
        print(f"  w_e: [{plateau_samples[:, 1].min():.4f} - {plateau_samples[:, 1].max():.4f}] (Center: {best_pso[1]:.4f})")
        print(f"  w_i: [{plateau_samples[:, 2].min():.4f} - {plateau_samples[:, 2].max():.4f}] (Center: {best_pso[2]:.4f})")
        print(f"  d_c: [{plateau_samples[:, 3].min():.1f} - {plateau_samples[:, 3].max():.1f}] m/s (Center: {best_pso[3]:.1f})")
    else:
        print("No perturbed sample retained F1 >= target_f1; the peak plateau is very narrow.")


if __name__ == "__main__":
    start_time = time.perf_counter()
    mp.freeze_support()
    main()

    elapsed_seconds = time.perf_counter() - start_time
    hours, rem = divmod(elapsed_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    formatted_time = f"{int(hours):02d}:{int(minutes):02d}:{seconds:04.1f}"
    print(f"\nTotal execution time: {formatted_time}")
