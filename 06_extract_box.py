#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_extract_box.py
Extract a local orbital bounding box around a target asteroid family for the
anisotropic single-stage HCM metric optimization experiment.

Steps:
  1. Load catalog_ml.parquet produced by 01_load_catalog.py.
  2. Select all reference AFP members of the target family (e.g., 158 Koronis).
  3. Determine the family's orbital extrema in (a, e, sinI).
  4. Expand the bounding box by fixed margins (default: +/-0.03 au in a,
     +/-0.02 in e and sinI) to include the surrounding local background.
  5. Filter all high-quality (good == True) objects inside this box and label
     target family members with their family ID and all other objects with 0.
  6. Save the 6-column tab-separated file box_family_<ID>.txt ready for
     07_checkHCMmetric_pso.py, 08_map_plateau.py, 09_bootstrap_pso.py, and
     10_plot_learned_metric.py.

Usage:
    python 06_extract_box.py 158
"""

import sys
import time

import numpy as np
import pandas as pd


def create_bounding_box(input_parquet, family_id, output_txt, margins):
    """Extract all high-quality objects within an expanded box around family_id."""
    print(f"Loading catalog: {input_parquet}...")

    try:
        df = pd.read_parquet(input_parquet)
    except FileNotFoundError:
        print(f"Error: File '{input_parquet}' was not found.")
        return

    # 1. Select members of the target family
    target_fam_str = str(family_id)
    fam_mask = df['fam'] == target_fam_str
    fam_members = df[fam_mask]

    if len(fam_members) == 0:
        print(f"Error: Family {family_id} was not found in the catalog (or has no label).")
        return

    # 2. Compute orbital extrema of the target family
    a_min, a_max = fam_members['a'].min(), fam_members['a'].max()
    e_min, e_max = fam_members['e'].min(), fam_members['e'].max()
    i_min, i_max = fam_members['sinI'].min(), fam_members['sinI'].max()

    # 3. Expand boundaries by the specified margins to capture local background
    da, de, di = margins
    box_a_min, box_a_max = a_min - da, a_max + da
    box_e_min, box_e_max = e_min - de, e_max + de
    box_i_min, box_i_max = i_min - di, i_max + di

    # 4. Filter all high-quality objects inside the bounding box
    # (includes target family members, background, and any neighboring families)
    box_mask = (
        (df['good'] == True) &
        (df['a'] >= box_a_min) & (df['a'] <= box_a_max) &
        (df['e'] >= box_e_min) & (df['e'] <= box_e_max) &
        (df['sinI'] >= box_i_min) & (df['sinI'] <= box_i_max)
    )

    box_df = df[box_mask].copy()

    # 5. Assign binary target label (6th column): family_id for members, 0 otherwise
    box_df['label'] = np.where(box_df['fam'] == target_fam_str, int(family_id), 0)

    # 6. Format and export 6-column table for the PSO metric optimization scripts
    out_df = box_df[['id', 'H', 'a', 'e', 'sinI', 'label']]
    out_df.to_csv(output_txt, sep='\t', index=False, header=False)

    # Summary statistics
    n_total = len(out_df)
    n_fam = (out_df['label'] == int(family_id)).sum()
    n_bg = n_total - n_fam

    print("-" * 45)
    print(f"Orbital extrema of family {family_id}:")
    print(f"   a    : [{a_min:.4f}, {a_max:.4f}] au")
    print(f"   e    : [{e_min:.4f}, {e_max:.4f}]")
    print(f"   sinI : [{i_min:.4f}, {i_max:.4f}]")
    print("-" * 45)
    print(f"Created bounding box (margins: +/-{da} au in a, +/-{de} in e, +/-{di} in sinI):")
    print(f"   Total objects:      {n_total}")
    print(f"   Family members:     {n_fam}")
    print(f"   Background objects: {n_bg}")
    print(f"Saved output to: {output_txt}")


if __name__ == "__main__":
    start_time = time.perf_counter()

    if len(sys.argv) < 2:
        print("Error: Asteroid family ID not provided.")
        print(f"Usage: python {sys.argv[0]} <family_id>")
        sys.exit(1)

    ast_id = sys.argv[1]
    input_filename = "catalog_ml.parquet"
    output_filename = f"box_family_{ast_id}.txt"

    print(f"Processing family {ast_id}...")
    print(f"Output will be saved to: {output_filename}")

    margin_a = 0.03  # Semi-major axis margin in au (default: 0.03)
    margin_e = 0.02  # Eccentricity margin (default: 0.02)
    margin_i = 0.02  # Sine of inclination margin (default: 0.02)

    margins = (margin_a, margin_e, margin_i)
    create_bounding_box(input_filename, ast_id, output_filename, margins)

    elapsed_seconds = time.perf_counter() - start_time
    hours, rem = divmod(elapsed_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    formatted_time = f"{int(hours):02d}:{int(minutes):02d}:{seconds:04.1f}"
    print(f"\nTotal execution time: {formatted_time}")
