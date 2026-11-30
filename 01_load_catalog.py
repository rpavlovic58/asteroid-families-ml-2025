#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_load_catalog.py
Parse the AFP proper-elements catalogs (.pro), uncertainty files (.sig),
family membership and family summary lists; merge everything, apply the
quality filter and save the working dataset.

Input files (same directory, AFP release of January 2025):
    afp.num.pro.txt  afp.num.sig
    afp.mult.pro.txt afp.mult.sig
    afp.sing.pro.txt afp.sing.sig
    afp.fam.members.txt
    afp.fam.summary.txt

Output:
    catalog_ml.parquet   -- full merged catalog with quality flags
    members.parquet, summary.parquet

Column layout of the .pro files:
    designation  H  a  e  sinI  n  g  s  LyapunovTime  Tint
Column layout of the .sig files:
    designation  sig_a  sig_e  sig_sinI  dmax_a  dmax_e  dmax_sinI
"""

import pandas as pd

PRO_COLS = ['id', 'H', 'a', 'e', 'sinI', 'n', 'g', 's', 'lyap', 'tint']
SIG_COLS = ['id', 'sig_a', 'sig_e', 'sig_sinI', 'dmax_a', 'dmax_e', 'dmax_sinI']

# ----------------------------------------------------------------- catalogs
dfs = []
for name in ['num', 'mult', 'sing']:
    df = pd.read_csv(f'afp.{name}.pro.txt', sep=r'\s+', names=PRO_COLS,
                     dtype={'id': str})
    dfs.append(df.assign(src=name))
    print(f'{name}: {len(df)} objects')
cat = pd.concat(dfs, ignore_index=True)
print(f'total: {len(cat)}')

# ------------------------------------------------------------ uncertainties
sigs = []
for name in ['num', 'mult', 'sing']:
    s = pd.read_csv(f'afp.{name}.sig', sep=r'\s+', engine='python',
                    names=SIG_COLS, dtype={'id': str})
    sigs.append(s)
sig = pd.concat(sigs, ignore_index=True).drop_duplicates('id')
cat = cat.merge(sig[['id', 'sig_a', 'sig_e', 'sig_sinI']], on='id', how='left')

# -------------------------------------------------------- family membership
# columns: id  H  a  e  sinI  family_id ; some objects appear twice
# (double classification) -- keep the first listed family
mem = pd.read_csv('afp.fam.members.txt', sep=r'\s+', engine='python',
                  names=['id', 'H', 'a', 'e', 'sinI', 'fam'],
                  dtype={'id': str, 'fam': str})
n_dup = mem.id.duplicated(keep=False).sum()
print(f'family members: {len(mem)}, rows with double classification: {n_dup}')
mem_u = mem.drop_duplicates('id', keep='first')

# family summary: id  name  cutoff  N  region  (tab-separated, names may
# contain spaces -- parse manually, last three tokens are cutoff, N, region)
rows = []
for line in open('afp.fam.summary.txt'):
    toks = line.split()
    if len(toks) >= 5:
        rows.append({'fam': toks[0], 'name': ' '.join(toks[1:-3]),
                     'cutoff': toks[-3], 'N': int(toks[-2]),
                     'region': toks[-1]})
summ = pd.DataFrame(rows)
print(f'families in summary: {len(summ)}')

cat['fam'] = cat.id.map(mem_u.set_index('id')['fam'])
n_unmatched = (~mem_u.id.isin(cat.id)).sum()
print(f'members not matched to the catalog by designation: {n_unmatched}')
print(f'in families: {cat.fam.notna().sum()}, background: {cat.fam.isna().sum()}')

# ------------------------------------------------------------ quality flags
LYAP_MIN = 20.0          # kyr; shorter Lyapunov time -> strongly chaotic
SIG_A_MAX, SIG_E_MAX, SIG_SINI_MAX = 1e-3, 1e-2, 1e-2

cat['chaotic'] = cat.lyap.abs() < LYAP_MIN
cat['bad_sig'] = ((cat.sig_a > SIG_A_MAX) | (cat.sig_e > SIG_E_MAX)
                  | (cat.sig_sinI > SIG_SINI_MAX))
cat['good'] = (~cat.chaotic & ~cat.bad_sig & cat.sig_a.notna()
               & (cat.H < 90) & (cat.H > 0))
print(f'chaotic: {cat.chaotic.mean():.1%}, large sigma: {cat.bad_sig.mean():.1%}, '
      f'good: {cat.good.mean():.1%}')

cat.to_parquet('catalog_ml.parquet')
mem.to_parquet('members.parquet')
summ.to_parquet('summary.parquet')
print('saved catalog_ml.parquet')
