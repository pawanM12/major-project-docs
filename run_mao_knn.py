import numpy as np
import pandas as pd
import json
import os
from thdoa_amgwo import run

# Load data
df = pd.read_csv('mao_padel_preprocessed_fixed.csv')
feature_cols = [c for c in df.columns if c not in ['Name', 'label']]
X = df[feature_cols].values.astype(np.float64)
y = df['label'].values.astype(int)

print(f"Compounds: {X.shape[0]} | Features: {X.shape[1]}")
print(f"Labels: {np.bincount(y)}\n")

N_RUNS = 2
OUTPUT_FILE = 'mao_results_knn.json'

if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE, 'r') as f:
        output = json.load(f)
    completed = len(output['results'])
    print(f"Resuming: {completed} runs already done.")
else:
    output = {'dataset': 'MAO', 'descriptor': 'PaDEL',
              'classifier': 'KNN', 'results': []}
    completed = 0

for i in range(completed, N_RUNS):
    np.random.seed(42 + i)
    print(f"--- Run {i+1}/{N_RUNS} ---")
    mask, acc, feat, elapsed, _ = run(X, y)
    result = {
        'run': i + 1,
        'accuracy': float(acc),
        'n_features': int(feat),
        'runtime_s': round(elapsed, 2)
    }
    output['results'].append(result)
    print(f"acc={acc:.4f}  features={feat}  time={elapsed:.1f}s")

    with open(OUTPUT_FILE, 'w') as f:
        json.dump(output, f, indent=2)

accs  = [r['accuracy']   for r in output['results']]
feats = [r['n_features'] for r in output['results']]

print(f"\nMean Accuracy : {np.mean(accs):.4f} ± {np.std(accs):.4f}")
print(f"Mean Features : {np.mean(feats):.1f} ± {np.std(feats):.1f}")
print(f"Feature Reduction: {(1 - np.mean(feats)/X.shape[1])*100:.1f}%")
print(f"Saved → {OUTPUT_FILE}")