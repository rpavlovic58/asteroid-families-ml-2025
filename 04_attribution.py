#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_attribution.py
Apply the trained Random Forest to all high-quality background asteroids,
export the candidate members at the adopted probability threshold and
produce the overview figures.

Input : catalog_ml.parquet, rf.pkl, summary.parquet
Output: bg_predictions.parquet, family_candidates_p90.csv,
        families_overview.png, new_candidates.png
"""

import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FEATURES = ['a', 'e', 'sinI', 'g', 's', 'H']
THRESHOLD = 0.9
CHUNK = 100_000

cat = pd.read_parquet('catalog_ml.parquet')
summ = pd.read_parquet('summary.parquet')
name_map = summ.set_index('fam')['name'].to_dict()
rf = pickle.load(open('rf.pkl', 'rb'))

# ------------------------------------------------- chunked predict_proba
bg = cat[cat.good & cat.fam.isna()].reset_index(drop=True)
print(f'applying to {len(bg)} background asteroids')
preds, probs = [], []
for i in range(0, len(bg), CHUNK):
    Xc = bg.iloc[i:i + CHUNK][FEATURES].to_numpy(np.float32)
    P = rf.predict_proba(Xc)
    j = P.argmax(1)
    preds.append(rf.classes_[j])
    probs.append(P[np.arange(len(j)), j])
bg['pred'] = np.concatenate(preds)
bg['prob'] = np.concatenate(probs)
bg[['id', 'a', 'e', 'sinI', 'H', 'pred', 'prob', 'src']].to_parquet(
    'bg_predictions.parquet')

nf = bg.pred != 'BG'
print(f'family as top prediction: {nf.sum()} ({nf.mean():.1%})')
for thr in (0.5, 0.7, 0.9, 0.95):
    print(f'  p>={thr:.2f}: {(nf & (bg.prob >= thr)).sum()} candidates')

cand = bg[nf & (bg.prob >= THRESHOLD)].copy()
cand['family'] = cand.pred.map(name_map)
cand.sort_values(['pred', 'prob'], ascending=[True, False])[
    ['id', 'family', 'pred', 'prob', 'a', 'e', 'sinI', 'H', 'src']
].to_csv('family_candidates_p90.csv', index=False)
print(f'exported {len(cand)} candidates at p >= {THRESHOLD}')

top = cand.pred.value_counts().head(12)
for f, n in top.items():
    base = (cat.fam == f).sum()
    print(f'  {name_map.get(f, f):<12} +{n:>5}  (known: {base}, +{100*n/base:.0f}%)')

# ------------------------------------------------------ overview figures
famall = cat[cat.fam.notna()]
bgall = cat[cat.fam.isna()]

fig, ax = plt.subplots(figsize=(13, 7), dpi=115)
ax.scatter(bgall.a, bgall.sinI, s=0.05, c='lightgray', alpha=0.4, lw=0,
           label=f'Background ({len(bgall):,})')
top12 = cat.fam.value_counts().head(12).index
cmap = plt.cm.tab20(np.linspace(0, 1, 12))
for i, f in enumerate(top12):
    sub = cat[cat.fam == f]
    ax.scatter(sub.a, sub.sinI, s=0.3, c=[cmap[i]], alpha=0.6, lw=0,
               label=f'{name_map.get(f, f)} ({len(sub):,})')
oth = cat[cat.fam.notna() & ~cat.fam.isin(top12)]
ax.scatter(oth.a, oth.sinI, s=0.15, c='dimgray', alpha=0.5, lw=0,
           label=f'Other families ({len(oth):,})')
ax.set_xlim(1.6, 3.4); ax.set_ylim(0, 0.5)
ax.set_xlabel('Proper semi-major axis $a_p$ [AU]')
ax.set_ylabel('Sine of proper inclination $\\sin i_p$')
ax.legend(loc='upper left', fontsize=7.5, markerscale=18, ncol=2)
plt.tight_layout()
plt.savefig('families_overview.png', bbox_inches='tight')

fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=115)
panels = [('a', 'sinI', 'Proper semi-major axis $a_p$ [AU]',
           'Sine of proper inclination $\\sin i_p$', (1.6, 3.4), (0, 0.5)),
          ('a', 'e', 'Proper semi-major axis $a_p$ [AU]',
           'Proper eccentricity $e_p$', (1.6, 3.4), (0, 0.4))]
for ax, (x, yv, xl, yl, xlim, ylim) in zip(axes, panels):
    ax.scatter(bgall[x], bgall[yv], s=0.04, c='#dddddd', alpha=0.35, lw=0)
    ax.scatter(famall[x], famall[yv], s=0.1, c='#5b8dd9', alpha=0.5, lw=0)
    ax.scatter(cand[x], cand[yv], s=0.5, c='#d13b3b', alpha=0.8, lw=0)
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
plt.tight_layout()
plt.savefig('new_candidates.png', bbox_inches='tight')
print('saved figures')
