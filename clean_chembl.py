import pandas as pd
import numpy as np
import re

# ── 1. Load ──────────────────────────────────────────────
df = pd.read_csv('chembl_egfr_raw.csv', sep=';', low_memory=False)
print(f"Step 1 — Raw records loaded:       {len(df)}")

# ── 2. Drop missing SMILES and IC50 ─────────────────────
df = df.dropna(subset=['Smiles', 'Standard Value'])
print(f"Step 2 — After dropping missing:   {len(df)}")

# ── 3. Convert IC50 to numeric ───────────────────────────
df['Standard Value'] = pd.to_numeric(df['Standard Value'], errors='coerce')
df = df.dropna(subset=['Standard Value'])
print(f"Step 3 — After numeric conversion: {len(df)}")

# ── 4. Keep largest fragment (removes salts) ─────────────
def keep_largest_fragment(smi):
    if pd.isna(smi):
        return None
    parts = str(smi).split('.')
    return max(parts, key=len)

df['Smiles'] = df['Smiles'].apply(keep_largest_fragment)
print(f"Step 4 — After fragment cleaning:  {len(df)}")

# ── 5. Basic SMILES validation ───────────────────────────
def basic_smiles_check(smi):
    if pd.isna(smi) or len(str(smi)) < 2:
        return False
    return bool(re.search(r'[A-Za-z]', str(smi)))

df = df[df['Smiles'].apply(basic_smiles_check)]
print(f"Step 5 — After SMILES check:       {len(df)}")

# ── 6. Deduplicate — median IC50 per unique SMILES ───────
df = df.groupby('Smiles', as_index=False).agg(
    IC50_nM=('Standard Value', 'median'),
    ChEMBL_ID=('Molecule ChEMBL ID', 'first'),
    MW=('Molecular Weight', 'first'),
    AlogP=('AlogP', 'first')
)
print(f"Step 6 — After deduplication:      {len(df)}")

# ── 7. Binarize at 1000 nM ───────────────────────────────
df['label'] = (df['IC50_nM'] <= 1000).astype(int)
df = df.rename(columns={'Smiles': 'smiles'})

# ── 8. Report ────────────────────────────────────────────
n_active   = df['label'].sum()
n_inactive = (df['label'] == 0).sum()
print(f"\n{'='*45}")
print(f"  FINAL DATASET SUMMARY")
print(f"{'='*45}")
print(f"  Total compounds  : {len(df)}")
print(f"  Active  (<=1000nM): {n_active} ({n_active/len(df)*100:.1f}%)")
print(f"  Inactive(>1000nM): {n_inactive} ({n_inactive/len(df)*100:.1f}%)")
print(f"{'='*45}")

# ── 9. Save ──────────────────────────────────────────────
out = ['smiles', 'IC50_nM', 'label', 'ChEMBL_ID', 'MW', 'AlogP']
df[out].to_csv('chembl_egfr_clean.csv', index=False)
print(f"\n  Saved to chembl_egfr_clean.csv")