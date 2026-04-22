import numpy as np
import pandas as pd
from thdoa_amgwo import run
import json


def run_convergence_dataset(csv_path, dataset_name, n_runs=5, seed=42):
    print(f"\n{'='*55}")
    print(f"  Convergence: {dataset_name}")
    print(f"  Runs: {n_runs}")
    print(f"{'='*55}")
    df = pd.read_csv(csv_path)
    y  = df['label'].values
    X  = df.drop(columns=['label', 'smiles']).values
    print(f"  Shape: {X.shape}\n")

    all_thdoa_conv = []
    all_gwo_conv   = []

    for i in range(n_runs):
        np.random.seed(seed + i)
        print(f"  Run {i+1}/{n_runs}...", end=' ', flush=True)
        _, acc, feat_count, elapsed, conv = run(
            X, y, track_convergence=True)
        all_thdoa_conv.append(conv['thdoa'])
        all_gwo_conv.append(conv['gwo'])
        print(f"acc={acc:.4f}  features={feat_count}  "
              f"time={elapsed:.1f}s")

    def pad_and_mean(curves):
        max_len = max(len(c) for c in curves)
        padded  = [c + [c[-1]] * (max_len - len(c)) for c in curves]
        arr     = np.array(padded)
        return arr.mean(axis=0).tolist(), arr.std(axis=0).tolist()

    thdoa_mean, thdoa_std = pad_and_mean(all_thdoa_conv)
    gwo_mean,   gwo_std   = pad_and_mean(all_gwo_conv)

    print(f"\n  THDOA: {len(thdoa_mean)} iters  "
          f"{thdoa_mean[0]:.4f} -> {thdoa_mean[-1]:.4f}")
    print(f"  GWO:   {len(gwo_mean)} iters  "
          f"{gwo_mean[0]:.4f} -> {gwo_mean[-1]:.4f}")

    out = {
        'dataset': dataset_name, 'n_runs': n_runs,
        'thdoa_convergence_mean': thdoa_mean,
        'thdoa_convergence_std':  thdoa_std,
        'gwo_convergence_mean':   gwo_mean,
        'gwo_convergence_std':    gwo_std,
    }
    fname = dataset_name.lower().replace(' ', '_') + '_convergence.json'
    with open(fname, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"  Saved to {fname}")
    return out


if __name__ == '__main__':
    datasets = [
        ('dhfr_preprocessed.csv', 'DHFR'),
        ('b3db_preprocessed.csv', 'B3DB'),
        ('ames_preprocessed.csv',  'Ames'),
    ]
    for csv_path, name in datasets:
        run_convergence_dataset(csv_path, name, n_runs=5)
    print("\nConvergence tracking complete.")