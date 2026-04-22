from tdc.single_pred import Tox
import pandas as pd

# ── 1. Download Ames dataset from TDC ────────────────────
print("Downloading Ames dataset from TDC...")
data = Tox(name='AMES')
df = data.get_data()

print(f"\nColumns found: {list(df.columns)}")
print(f"Total records: {len(df)}")
print(f"\nFirst 3 rows:")
print(df.head(3).to_string())