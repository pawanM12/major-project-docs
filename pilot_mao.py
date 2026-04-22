import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.svm import SVC
import time

df = pd.read_csv('mao_preprocessed.csv')
y  = df['label'].values
X  = df.drop(columns=['label','smiles']).values

print(f"Shape: {X.shape}")
print(f"Balance: {y.sum()} active / {(y==0).sum()} inactive")

# Time ONE fitness evaluation
from sklearn.feature_selection import mutual_info_classif
mi = mutual_info_classif(X, y, random_state=42)
top30 = np.argsort(-mi)[:30]
sol = np.zeros(X.shape[1], dtype=int)
sol[top30] = 1

print(f"\nTiming single SVM fitness eval (30 features from 1284)...")
t0 = time.time()
clf = SVC(kernel='rbf', C=1.0, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
acc = np.mean(cross_val_score(clf, X[:,sol==1], y, cv=cv))
elapsed = time.time() - t0
print(f"Time: {elapsed:.2f}s  Accuracy: {acc:.4f}")

# Estimate total experiment time
# THDOA: 20 agents x 50 iters = ~1000 evals
# GWO: 30 agents x 50 iters = ~1500 evals
# Total per run: ~2500 evals
total_evals = 2500
est_per_run = elapsed * total_evals
est_20_runs = est_per_run * 20
print(f"\nEstimated time per run : {est_per_run/60:.1f} minutes")
print(f"Estimated 20 runs total: {est_20_runs/3600:.1f} hours")

if est_per_run < 600:
    print("\nGREEN: Proceed with full experiments")
elif est_per_run < 1800:
    print("\nYELLOW: Reduce to 10 runs instead of 20")
else:
    print("\nRED: SVM too slow — need to reduce agents/iterations")