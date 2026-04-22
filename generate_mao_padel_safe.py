import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import warnings, os, time, subprocess, sys
warnings.filterwarnings('ignore')

df = pd.read_csv('mao_balanced.csv')
print(f"Total compounds: {len(df)}")

CHUNK = 5
all_desc = []
all_smiles = []
all_labels = []

for start in range(0, len(df), CHUNK):
    end = min(start + CHUNK, len(df))
    chunk = df.iloc[start:end]
    smi_file = 'chunk_temp.smi'
    out_file = 'chunk_out.csv'

    with open(smi_file, 'w') as f:
        for _, row in chunk.iterrows():
            f.write(f"{row['canonical_smiles']}\t{row['molecule_chembl_id']}\n")

    # Run PaDEL as a completely separate subprocess with fresh JVM
    cmd = [
        sys.executable, '-c',
        f"""
from padelpy import padeldescriptor
padeldescriptor(
    mol_dir='{smi_file}', d_file='{out_file}',
    descriptortypes=None, detectaromaticity=True,
    standardizenitro=True, standardizetautomers=True,
    threads=1, removesalt=True, log=False,
    fingerprints=False, d_2d=True, d_3d=False
)
"""
    ]

    try:
        result = subprocess.run(cmd, timeout=120, capture_output=True)
        if result.returncode == 0 and os.path.exists(out_file):
            chunk_df = pd.read_csv(out_file)
            if 'Name' in chunk_df.columns:
                chunk_df = chunk_df.drop(columns=['Name'])
            all_desc.append(chunk_df)
            all_smiles.extend(chunk['canonical_smiles'].tolist())
            all_labels.extend(chunk['label'].tolist())
            print(f"Chunk {start}-{end}: OK")
        else:
            print(f"Chunk {start}-{end}: SKIPPED")
    except subprocess.TimeoutExpired:
        print(f"Chunk {start}-{end}: TIMEOUT - SKIPPED")

    for f in [smi_file, out_file]:
        if os.path.exists(f): os.remove(f)

print(f"\nProcessed: {len(all_smiles)} compounds")
desc_df = pd.concat(all_desc, ignore_index=True)
desc_df = desc_df.apply(pd.to_numeric, errors='coerce')
desc_df = desc_df.dropna(axis=1, thresh=len(desc_df)-int(0.2*len(desc_df)))
desc_df = desc_df.fillna(desc_df.median())
desc_df = desc_df.loc[:, desc_df.var() > 0]

scaler = MinMaxScaler()
desc_arr = scaler.fit_transform(desc_df)
desc_df = pd.DataFrame(desc_arr, columns=desc_df.columns)

final = desc_df.copy()
final.insert(0, 'smiles', all_smiles)
final.insert(0, 'label', all_labels)

print(f"Final: {final.shape[0]} x {final.shape[1]-2}")
print(f"Balance: {int(final['label'].sum())} active / {int((final['label']==0).sum())} inactive")
final.to_csv('mao_padel_preprocessed.csv', index=False)
print("Saved: mao_padel_preprocessed.csv")
print("Ready for experiments.")