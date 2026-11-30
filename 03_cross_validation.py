#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_cross_validation.py
Five-fold stratified cross-validation of the Random Forest and the
calibration analysis on the out-of-fold predictions (reliability diagram,
expected calibration error, precision vs. probability threshold).

Input : train_pool.parquet
Output: cv_fold{0..4}.npz, calibration.png
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

FEATURES = ['a', 'e', 'sinI', 'g', 's', 'H']
N_FOLDS = 5

pool = pd.read_parquet('train_pool.parquet')
X = pool[FEATURES].to_numpy(np.float32)
y = np.asarray(pool.label.astype(str))

# --------------------------------------------------------------- CV folds
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
accs, f1s = [], []
for k, (tr, te) in enumerate(skf.split(X, y)):
    rf = RandomForestClassifier(n_estimators=80, min_samples_leaf=4,
                                random_state=k, n_jobs=-1)
    rf.fit(X[tr], y[tr])
    P = rf.predict_proba(X[te]).astype(np.float32)
    j = P.argmax(1)
    pred = rf.classes_[j]
    prob = P[np.arange(len(j)), j]
    np.savez_compressed(f'cv_fold{k}.npz', te_idx=te, pred=pred,
                        prob=prob, y_true=y[te])
    accs.append(accuracy_score(y[te], pred))
    f1s.append(f1_score(y[te], pred, average='macro'))
    print(f'fold {k}: acc={accs[-1]:.4f} macroF1={f1s[-1]:.4f}')

print(f'\n{N_FOLDS}-fold CV: accuracy = {np.mean(accs):.4f} +/- {np.std(accs):.4f}')
print(f'{" ":11}macro F1 = {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}')

# --------------------------------------------- calibration (out-of-fold)
pred = np.concatenate([np.load(f'cv_fold{k}.npz', allow_pickle=True)['pred']
                       for k in range(N_FOLDS)])
prob = np.concatenate([np.load(f'cv_fold{k}.npz', allow_pickle=True)['prob']
                       for k in range(N_FOLDS)])
ytrue = np.concatenate([np.load(f'cv_fold{k}.npz', allow_pickle=True)['y_true']
                        for k in range(N_FOLDS)])
correct = pred == ytrue

bins = np.linspace(0.3, 1.0, 15)
mids, emp, cnts = [], [], []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (prob >= lo) & (prob < hi)
    if m.sum() > 100:
        mids.append((lo + hi) / 2)
        emp.append(correct[m].mean())
        cnts.append(m.sum())
ece = np.average(np.abs(np.array(emp) - np.array(mids)), weights=cnts)
print(f'expected calibration error: {ece:.4f}')

fam_mask = pred != 'BG'
print('\nfamily-attribution precision vs threshold:')
for thr in (0.5, 0.7, 0.8, 0.9, 0.95):
    m = fam_mask & (prob >= thr)
    print(f'  p>={thr:.2f}: precision={correct[m].mean():.4f}  n={m.sum()}')

# ----------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), dpi=115)
ax[0].plot([0, 1], [0, 1], '--', c='gray', lw=1)
ax[0].plot(mids, emp, 'o-', c='#c23b3b')
ax[0].set_xlabel('Predicted probability (max class)')
ax[0].set_ylabel('Empirical accuracy')
ax[0].set_title(f'Reliability diagram, {N_FOLDS}-fold out-of-fold (ECE = {ece:.3f})')
ax[0].set_xlim(0.3, 1); ax[0].set_ylim(0.3, 1)

thrs = np.linspace(0.5, 0.99, 30)
precs = [correct[fam_mask & (prob >= t)].mean() for t in thrs]
ns = [(fam_mask & (prob >= t)).sum() for t in thrs]
ax[1].plot(thrs, precs, c='#2b6cb0')
ax2 = ax[1].twinx()
ax2.plot(thrs, ns, c='#888', ls=':')
ax[1].set_xlabel('Probability threshold')
ax[1].set_ylabel('Precision')
ax2.set_ylabel('Retained attributions')
ax[1].set_title('Precision-coverage trade-off')
ax[1].axvline(0.9, c='k', lw=0.6, ls='--')
plt.tight_layout()
plt.savefig('calibration.png', bbox_inches='tight')
print('saved calibration.png')
