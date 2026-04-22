import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from thdoa_amgwo_svm import run_thdoa_amgwo

# Load data
df = pd.read_csv('mao_padel_preprocessed_fixed.csv')
feature_cols = [c for c in df.columns if c not in ['Name', 'label']]
X = df[feature_cols].values.astype(np.float64)
y = df['label'].values.astype(int)

# Pre-filter to top 20% features by MI
mi = mutual_info_classif(X, y, random_state=42)
top_idx = np.argsort(mi)[::-1][:int(0.2 * X.shape[1])]
X = X[:, top_idx]
print(f"Features after MI filter: {X.shape[1]}")

# Sample 68 molecules (34 active + 34 inactive)
rng = np.random.default_rng(42)
sampled = np.concatenate([
    rng.choice(np.where(y == 1)[0], 34, replace=False),
    rng.choice(np.where(y == 0)[0], 34, replace=False)
])
X_small = X[sampled]
y_small = y[sampled]

print(f"Subset: {X_small.shape[0]} compounds, {X_small.shape[1]} features\n")

# Run 3 times
results = []
for i in range(3):
    print(f"--- Run {i+1}/3 ---")
    r = run_thdoa_amgwo(X_small, y_small, seed=100+i)
    results.append(r)

accs  = [r['accuracy']   for r in results]
aucs  = [r['auc']        for r in results]
feats = [r['n_features'] for r in results]

print(f"\nMean Accuracy : {np.mean(accs):.4f} ± {np.std(accs):.4f}")
print(f"Mean AUC      : {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
print(f"Mean Features : {np.mean(feats):.1f}")
print(f"CHHO-CS target: 0.9618")