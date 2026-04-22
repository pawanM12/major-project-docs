import pandas as pd
import re
from tdc.single_pred import Tox

# ── 1. Load ──────────────────────────────────────────────
print("Loading Ames dataset...")
data = Tox(name='AMES')
df = data.get_data()
print(f"Step 1 — Raw records loaded:       {len(df)}")

# ── 2. Rename columns to standard names ──────────────────
df = df.rename(columns={'Drug': 'smiles', 'Y': 'label'})
df = df[['smiles', 'label', 'Drug_ID']].copy()

# ── 3. Drop missing values ───────────────────────────────
df = df.dropna(subset=['smiles', 'label'])
print(f"Step 2 — After dropping missing:   {len(df)}")

# ── 4. Basic SMILES validation ───────────────────────────
def basic_smiles_check(smi):
    if pd.isna(smi) or len(str(smi)) < 2:
        return False
    return bool(re.search(r'[A-Za-z]', str(smi)))

df = df[df['smiles'].apply(basic_smiles_check)]
print(f"Step 3 — After SMILES check:       {len(df)}")

# ── 5. Keep largest fragment (remove salts) ──────────────
def keep_largest_fragment(smi):
    if pd.isna(smi):
        return None
    parts = str(smi).split('.')
    return max(parts, key=len)

df['smiles'] = df['smiles'].apply(keep_largest_fragment)
print(f"Step 4 — After fragment cleaning:  {len(df)}")

# ── 6. Deduplicate by SMILES ─────────────────────────────
df = df.drop_duplicates(subset=['smiles'], keep='first')
print(f"Step 5 — After deduplication:      {len(df)}")

# ── 7. Convert label to integer ──────────────────────────
df['label'] = df['label'].astype(int)

# ── 8. Report ────────────────────────────────────────────
n_mutagen     = df['label'].sum()
n_nonmutagen  = (df['label'] == 0).sum()
print(f"\n{'='*45}")
print(f"  FINAL AMES DATASET SUMMARY")
print(f"{'='*45}")
print(f"  Total compounds    : {len(df)}")
print(f"  Mutagen  (label=1) : {n_mutagen} ({n_mutagen/len(df)*100:.1f}%)")
print(f"  Non-mut  (label=0) : {n_nonmutagen} ({n_nonmutagen/len(df)*100:.1f}%)")
print(f"{'='*45}")

# ── 9. Save ──────────────────────────────────────────────
df[['smiles', 'label', 'Drug_ID']].to_csv('ames_clean.csv', index=False)
print(f"\n  Saved to ames_clean.csv")