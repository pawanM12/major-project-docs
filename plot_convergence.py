import json
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs('plots', exist_ok=True)

datasets = [
    ('B3DB', 'results_smote/b3db_checkpoint.json'),
    ('Ames', 'results_smote/ames_checkpoint.json')
]

# ── Plot 1: Convergence Curves ────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for col, (ds_name, path) in enumerate(datasets):
    try:
        data = json.load(open(path))
        runs = data['runs']

        # Stage 1 THDOA
        thdoa = [r['thdoa_convergence'] for r in runs if r.get('thdoa_convergence')]
        if thdoa:
            min_len = min(len(c) for c in thdoa)
            arr  = np.array([c[:min_len] for c in thdoa])
            mean = np.mean(arr, axis=0)
            std  = np.std(arr,  axis=0)
            x    = np.arange(len(mean))
            ax   = axes[0][col]
            ax.plot(x, mean, color='#2196F3', linewidth=2, label='Mean')
            ax.fill_between(x, mean-std, mean+std,
                            alpha=0.2, color='#2196F3', label='±1 Std')
            ax.set_title(f'{ds_name} — Stage 1 THDOA Convergence',
                         fontsize=12, fontweight='bold')
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Fitness Value')
            ax.legend()
            ax.grid(True, alpha=0.3)

        # Stage 2 CAMGWO
        camgwo = [r['camgwo_convergence'] for r in runs if r.get('camgwo_convergence')]
        if camgwo:
            min_len = min(len(c) for c in camgwo)
            arr  = np.array([c[:min_len] for c in camgwo])
            mean = np.mean(arr, axis=0)
            std  = np.std(arr,  axis=0)
            x    = np.arange(len(mean))
            ax   = axes[1][col]
            ax.plot(x, mean, color='#F44336', linewidth=2, label='Mean')
            ax.fill_between(x, mean-std, mean+std,
                            alpha=0.2, color='#F44336', label='±1 Std')
            ax.set_title(f'{ds_name} — Stage 2 CAMGWO Convergence',
                         fontsize=12, fontweight='bold')
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Fitness Value')
            ax.legend()
            ax.grid(True, alpha=0.3)

    except Exception as e:
        print(f"Error {ds_name}: {e}")

plt.suptitle('THDOA-CAMGWO Convergence Analysis (10 runs)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/convergence_curves.png', dpi=300, bbox_inches='tight')
print("Saved: plots/convergence_curves.png")
plt.close()


# ── Plot 2: Feature Frequency ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

for col, (ds_name, path) in enumerate(datasets):
    try:
        data   = json.load(open(path))
        runs   = data['runs']
        n_runs = len(runs)

        freq = {}
        for r in runs:
            for fn in r.get('selected_features', []):
                freq[fn] = freq.get(fn, 0) + 1

        top15  = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:15]
        names  = [x[0] for x in top15]
        counts = [x[1] for x in top15]

        ax   = axes[col]
        bars = ax.barh(names[::-1], counts[::-1],
                       color='#4CAF50', edgecolor='white')
        ax.set_xlabel('Selection Frequency (out of 10 runs)')
        ax.set_title(f'{ds_name} — Top 15 Most Consistently Selected Features',
                     fontsize=12, fontweight='bold')
        ax.set_xlim(0, n_runs + 1)
        ax.axvline(x=n_runs * 0.5, color='red', linestyle='--',
                   alpha=0.6, label='50% threshold')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='x')
        for bar, count in zip(bars, counts[::-1]):
            ax.text(bar.get_width() + 0.1,
                    bar.get_y() + bar.get_height()/2,
                    f'{count}/{n_runs}', va='center', fontsize=9)

    except Exception as e:
        print(f"Error {ds_name}: {e}")

plt.tight_layout()
plt.savefig('plots/feature_frequency.png', dpi=300, bbox_inches='tight')
print("Saved: plots/feature_frequency.png")
plt.close()


# ── Plot 3: Results Comparison Bar Chart ──────────────────────────────────────
metrics  = ['Accuracy', 'AUC', 'Sensitivity', 'Specificity', 'Precision', 'F1', 'MCC']
b3db_our = [0.8869, 0.9571, 0.9236, 0.8230, 0.9010, 0.9121, 0.7542]
b3db_lda = [0.781,  0.840,  0.819,  None,   0.833,  0.826,  0.530 ]

fig, ax = plt.subplots(figsize=(14, 6))
x     = np.arange(len(metrics))
width = 0.35

bars1 = ax.bar(x - width/2, b3db_our, width,
               label='THDOA-CAMGWO (Ours)', color='#2196F3', alpha=0.85)
bars2 = ax.bar(x + width/2,
               [v if v else 0 for v in b3db_lda], width,
               label='LDA-RASAR (Banerjee 2024)', color='#FF9800', alpha=0.85)

ax.set_ylabel('Score')
ax.set_title('B3DB: THDOA-CAMGWO vs LDA-RASAR — All Metrics',
             fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{bar.get_height():.3f}', ha='center', va='bottom',
            fontsize=9, fontweight='bold', color='#1565C0')
for i, bar in enumerate(bars2):
    if b3db_lda[i]:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom',
                fontsize=9, color='#E65100')

plt.tight_layout()
plt.savefig('plots/b3db_comparison.png', dpi=300, bbox_inches='tight')
print("Saved: plots/b3db_comparison.png")
plt.close()


# ── Plot 4: Feature Reduction Summary ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))

categories = ['B3DB\nNo Selection', 'B3DB\nTHDOA-CAMGWO',
              'Ames\nNo Selection', 'Ames\nTHDOA-CAMGWO']
features   = [1328, 79.7, 1280, 134.5]
colors     = ['#EF9A9A', '#2196F3', '#EF9A9A', '#F44336']

bars = ax.bar(categories, features, color=colors, edgecolor='white', width=0.5)
ax.set_ylabel('Number of Features')
ax.set_title('Feature Reduction: THDOA-CAMGWO vs No Selection',
             fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')

for bar, val in zip(bars, features):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
            f'{val:.0f}', ha='center', va='bottom',
            fontsize=11, fontweight='bold')

ax.text(0.5, 700, '94.0%\nreduction', ha='center', fontsize=12,
        color='#1565C0', fontweight='bold')
ax.text(2.5, 700, '89.5%\nreduction', ha='center', fontsize=12,
        color='#B71C1C', fontweight='bold')

plt.tight_layout()
plt.savefig('plots/feature_reduction.png', dpi=300, bbox_inches='tight')
print("Saved: plots/feature_reduction.png")
plt.close()

print("\nAll 4 plots saved to plots/")
print("  convergence_curves.png")
print("  feature_frequency.png")
print("  b3db_comparison.png")
print("  feature_reduction.png")
