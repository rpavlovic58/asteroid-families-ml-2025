#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_new_families.py
Density-based search for new family candidates in the residual background,
followed by the three-stage vetting cascade:
  1) novelty     -- median distance to the nearest known-family member > 150 m/s
  2) compactness -- 90th-percentile radius < 250 m/s
  3) V-shape     -- Spearman rho(H, |a - a_c|) > 0.1  (Yarkovsky signature)

Coordinates: local Cartesian approximation of the Zappala et al. (1990)
metric, u1 = na*sqrt(5/4)*ln(a), u2 = na*sqrt(2)*e, u3 = na*sqrt(2)*sinI,
all in m/s, with na = 29784.7 / sqrt(a).

Input : catalog_ml.parquet, bg_predictions.parquet, summary.parquet
Output: clusters_raw.parquet, cluster_stats_full.parquet,
        new_family_candidates_summary.csv, new_family_candidates_members.csv,
        new_family_candidates.png
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.cluster import DBSCAN

V1AU = 29784.7            # heliocentric orbital velocity at 1 AU [m/s]
EPS, MIN_SAMPLES = 55.0, 30
ZONES = {'inner': (0.0, 2.5), 'middle': (2.5, 2.82), 'outer': (2.82, 9.0)}
D_KNOWN_MIN = 150.0       # m/s, novelty test
DISP90_MAX = 250.0        # m/s, compactness test
VSHAPE_RHO_MIN = 0.10     # Spearman rho, V-shape test
MIN_SIZE = 60


def zappala_coords(df):
    na = V1AU / np.sqrt(df.a)
    return pd.DataFrame({
        'u1': na * np.sqrt(5 / 4) * np.log(df.a),
        'u2': na * np.sqrt(2.0) * df.e,
        'u3': na * np.sqrt(2.0) * df.sinI,
    }, index=df.index)


cat = pd.read_parquet('catalog_ml.parquet')
bgp = pd.read_parquet('bg_predictions.parquet')

# residual background: good quality, not attributed at p >= 0.5
bg = cat[cat.good & cat.fam.isna()].merge(bgp[['id', 'pred', 'prob']],
                                          on='id', how='left')
clean = bg[(bg.pred == 'BG') | (bg.prob < 0.5)].copy()
clean = pd.concat([clean, zappala_coords(clean)], axis=1)
print(f'residual background: {len(clean)}')

fam = cat[cat.fam.notna()].copy()
fam = pd.concat([fam, zappala_coords(fam)], axis=1)

# ------------------------------------------------------------- clustering
parts = []
for zn, (lo, hi) in ZONES.items():
    sub = clean[(clean.a >= lo) & (clean.a < hi)].reset_index(drop=True)
    lab = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES, algorithm='kd_tree',
                 n_jobs=-1).fit_predict(sub[['u1', 'u2', 'u3']].to_numpy())
    sub['cluster'] = [f'{zn}_{l}' if l >= 0 else 'noise' for l in lab]
    print(f'{zn}: {lab.max() + 1} clusters, {(lab >= 0).sum()} clustered')
    parts.append(sub)
res = pd.concat(parts, ignore_index=True)
res.to_parquet('clusters_raw.parquet')

# ------------------------------------------------------- per-cluster tests
tree = cKDTree(fam[['u1', 'u2', 'u3']].to_numpy())
cl = res[res.cluster != 'noise'].copy()
d, idx = tree.query(cl[['u1', 'u2', 'u3']].to_numpy(), k=1)
cl['d_known'] = d
cl['nearest_fam'] = fam.fam.to_numpy()[idx]

rows = []
for c, g in cl.groupby('cluster'):
    u = g[['u1', 'u2', 'u3']].to_numpy()
    dist = np.linalg.norm(u - u.mean(0), axis=1)
    ok = (g.H > 0) & (g.H < 90)
    da = (g.a - g.a.mean()).abs()
    rho = spearmanr(g.H[ok], da[ok]).statistic if ok.sum() > 30 else np.nan
    num_ids = g.id[g.id.str.isdigit()]
    rows.append({'cluster': c, 'size': len(g),
                 'a_c': g.a.mean(), 'e_c': g.e.mean(), 'sinI_c': g.sinI.mean(),
                 'med_d_known': np.median(g.d_known),
                 'disp90': np.percentile(dist, 90),
                 'vshape_rho': rho,
                 'nearest_fam': g.nearest_fam.mode()[0],
                 'lowest_id': num_ids.astype(int).min() if len(num_ids) else None})
st = pd.DataFrame(rows)
st.to_parquet('cluster_stats_full.parquet')

# --------------------------------------------------------- vetting cascade
novel = st[(st.med_d_known > D_KNOWN_MIN) & (st['size'] >= MIN_SIZE)]
final = novel[(novel.disp90 < DISP90_MAX)
              & (novel.vshape_rho > VSHAPE_RHO_MIN)].sort_values(
                  'size', ascending=False)
print(f'clusters: {len(st)} | halo (rejected by novelty): '
      f'{(st.med_d_known <= D_KNOWN_MIN).sum()} | '
      f'candidates after all tests: {len(final)}')

summ = pd.read_parquet('summary.parquet')
name_map = summ.set_index('fam')['name'].to_dict()
final = final.assign(nearest_family=final.nearest_fam.map(
    lambda f: name_map.get(f, f)))
final.to_csv('new_family_candidates_summary.csv', index=False)
mem_out = cl[cl.cluster.isin(final.cluster)][
    ['id', 'cluster', 'a', 'e', 'sinI', 'H', 'src']]
mem_out.to_csv('new_family_candidates_members.csv', index=False)
print(f'members exported: {len(mem_out)}')

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(figsize=(13.5, 7), dpi=115)
ax.scatter(cat[cat.fam.isna()].a, cat[cat.fam.isna()].sinI,
           s=0.04, c='#e3e3e3', alpha=0.35, lw=0)
ax.scatter(fam.a, fam.sinI, s=0.08, c='#a9c4e8', alpha=0.5, lw=0)
cmap = plt.cm.gist_rainbow(np.linspace(0, 0.95, len(final)))
for i, (_, r) in enumerate(final.iterrows()):
    g = cl[cl.cluster == r.cluster]
    ax.scatter(g.a, g.sinI, s=2.5, c=[cmap[i]], alpha=0.9, lw=0)
    lbl = str(int(r.lowest_id)) if pd.notna(r.lowest_id) else r.cluster
    ax.annotate(lbl, (r.a_c, r.sinI_c), fontsize=6.5, fontweight='bold',
                xytext=(4, 4), textcoords='offset points')
ax.set_xlim(1.9, 3.35); ax.set_ylim(0, 0.5)
ax.set_xlabel('Proper semi-major axis $a_p$ [AU]')
ax.set_ylabel('Sine of proper inclination $\\sin i_p$')
plt.tight_layout()
plt.savefig('new_family_candidates.png', bbox_inches='tight')
print('saved new_family_candidates.png')
