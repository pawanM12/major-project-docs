import pandas as pd
import re

# ── 1. Load ──────────────────────────────────────────────
df = pd.read_csv('b3db_raw.tsv', sep='\t', low_memory=False)
print(f"Step 1 — Raw records loaded:       {len(df)}")

# ── 2. Keep only needed columns ──────────────────────────
df = df[['SMILES', 'BBB+/BBB-', 'compound_name', 'logBB', 'CID']].copy()

# ── 3. Drop missing SMILES or labels ─────────────────────
df = df.dropna(subset=['SMILES', 'BBB+/BBB-'])
print(f"Step 2 — After dropping missing:   {len(df)}")

# ── 4. Check label values ────────────────────────────────
print(f"         Label values found: {df['BBB+/BBB-'].unique()}")

# ── 5. Convert label to binary ───────────────────────────
# BBB+ = can cross blood brain barrier = 1 (positive class)
# BBB- = cannot cross                  = 0 (negative class)
df['label'] = (df['BBB+/BBB-'] == 'BBB+').astype(int)

# ── 6. Basic SMILES validation ───────────────────────────
def basic_smiles_check(smi):
    if pd.isna(smi) or len(str(smi)) < 2:
        return False
    return bool(re.search(r'[A-Za-z]', str(smi)))

df = df[df['SMILES'].apply(basic_smiles_check)]
print(f"Step 3 — After SMILES check:       {len(df)}")

# ── 7. Keep largest fragment (remove salts) ──────────────
def keep_largest_fragment(smi):
    if pd.isna(smi):
        return None
    parts = str(smi).split('.')
    return max(parts, key=len)

df['SMILES'] = df['SMILES'].apply(keep_largest_fragment)
print(f"Step 4 — After fragment cleaning:  {len(df)}")

# ── 8. Deduplicate by SMILES ─────────────────────────────
df = df.drop_duplicates(subset=['SMILES'], keep='first')
print(f"Step 5 — After deduplication:      {len(df)}")

# ── 9. Rename columns ────────────────────────────────────
df = df.rename(columns={'SMILES': 'smiles'})

# ── 10. Report ───────────────────────────────────────────
n_pos = df['label'].sum()
n_neg = (df['label'] == 0).sum()
print(f"\n{'='*45}")
print(f"  FINAL B3DB DATASET SUMMARY")
print(f"{'='*45}")
print(f"  Total compounds  : {len(df)}")
print(f"  BBB+  (label=1)  : {n_pos} ({n_pos/len(df)*100:.1f}%)")
print(f"  BBB-  (label=0)  : {n_neg} ({n_neg/len(df)*100:.1f}%)")
print(f"  logBB range      : {df['logBB'].min():.2f} to {df['logBB'].max():.2f}")
print(f"{'='*45}")

# ── 11. Save ─────────────────────────────────────────────
out = ['smiles', 'label', 'compound_name', 'logBB', 'CID']
df[out].to_csv('b3db_clean.csv', index=False)
print(f"\n  Saved to b3db_clean.csv")