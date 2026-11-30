#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_train_models.py
Build the training pool (families with >= 50 good members + an equally
sized random background sample), split into train/test, and compare
three classifiers: KNN, Random Forest and XGBoost.

Input : catalog_ml.parquet
Output: train_pool.parquet, X_tr/X_te/y_tr/y_te .npy, scaler.pkl,
        rf.pkl, xgb.pkl, per_family_metrics.csv
"""

import pickle
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

FEATURES = ['a', 'e', 'sinI', 'g', 's', 'H']
MIN_FAMILY_SIZE = 50
SEED = 42

# ------------------------------------------------------------ training pool
cat = pd.read_parquet('catalog_ml.parquet')
good = cat[cat.good]
fam_df = good[good.fam.notna()].copy()
bg_df = good[good.fam.isna()].copy()

fc = fam_df.fam.value_counts()
keep = fc[fc >= MIN_FAMILY_SIZE].index
fam_df = fam_df[fam_df.fam.isin(keep)]
print(f'families kept: {len(keep)}, members: {len(fam_df)}')

bg_sample = bg_df.sample(n=len(fam_df), random_state=SEED)
pool = pd.concat([fam_df.assign(label=fam_df.fam.astype(str)),
                  bg_sample.assign(label='BG')], ignore_index=True)
pool.to_parquet('train_pool.parquet')

X = pool[FEATURES].to_numpy(np.float32)
y = np.asarray(pool.label.astype(str))
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                          stratify=y, random_state=SEED)
np.save('X_tr.npy', X_tr); np.save('X_te.npy', X_te)
np.save('y_tr.npy', y_tr); np.save('y_te.npy', y_te)
print(f'train: {len(X_tr)}, test: {len(X_te)}, classes: {len(np.unique(y))}')


def report(name, y_true, y_pred, t0):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')
    print(f'{name:<28} acc={acc:.4f}  macroF1={f1:.4f}  ({time.time()-t0:.0f}s)')


# ----------------------------------------------------------------- 1) KNN
scaler = StandardScaler().fit(X_tr)
pickle.dump(scaler, open('scaler.pkl', 'wb'))
t0 = time.time()
knn = KNeighborsClassifier(n_neighbors=7, algorithm='kd_tree')
knn.fit(scaler.transform(X_tr), y_tr)
report('KNN (k=7)', y_te, knn.predict(scaler.transform(X_te)), t0)

# ------------------------------------------------------- 2) Random Forest
t0 = time.time()
rf = RandomForestClassifier(n_estimators=80, min_samples_leaf=4,
                            random_state=SEED, n_jobs=-1)
rf.fit(X_tr, y_tr)
pred_rf = rf.predict(X_te)
report('Random Forest (80 trees)', y_te, pred_rf, t0)
pickle.dump(rf, open('rf.pkl', 'wb'))

# feature importances
for f, v in sorted(zip(FEATURES, rf.feature_importances_), key=lambda x: -x[1]):
    print(f'  importance {f:>5}: {v:.3f}')

# per-class metrics
rep = classification_report(y_te, pred_rf, output_dict=True, zero_division=0)
rows = [{'class': k, **{m: v[m] for m in ('precision', 'recall', 'f1-score')},
         'support': int(v['support'])}
        for k, v in rep.items() if isinstance(v, dict)]
pd.DataFrame(rows).to_csv('per_family_metrics.csv', index=False)

# ----------------------------------------------------------- 3) XGBoost
# NOTE: with adequate hardware raise n_estimators (>= 500) and tune depth,
# learning_rate; the values below were forced by a 1-core/3 GB environment
# and are NOT a fair configuration.
t0 = time.time()
le = LabelEncoder().fit(y_tr)
xg = xgb.XGBClassifier(n_estimators=120, max_depth=7, learning_rate=0.3,
                       tree_method='hist', max_bin=128, n_jobs=-1,
                       random_state=SEED, verbosity=0)
xg.fit(X_tr, le.transform(y_tr))
report('XGBoost (reduced)', y_te, le.inverse_transform(xg.predict(X_te)), t0)
pickle.dump((xg, le), open('xgb.pkl', 'wb'))
