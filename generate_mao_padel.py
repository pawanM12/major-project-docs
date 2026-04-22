import pandas as pd
import numpy as np
from padelpy import padeldescriptor
from sklearn.preprocessing import MinMaxScaler
import warnings
import os
warnings.filterwarnings('ignore')

if __name__ == '__main__':
    print("="*55)
    print("MAO PaDEL Descriptor Generation")
    print("="*55)

    df = pd.read_csv('mao_balanced.csv')
    print(f"\nLoaded: {len(df)} compounds")
    print(f"Balance: {df['label'].sum()} active / "
          f"{(df['label']==0).sum()} inactive")

    # Write SMILES to temp file for PaDEL
    smiles_file = 'mao_smiles_temp.smi'
    with open(smiles_file, 'w') as f:
        for i, row in df.iterrows():
            f.write(f"{row['canonical_smiles']}\t{row['molecule_chembl_id']}\n")
    print(f"\nWrote {len(df)} SMILES to {smiles_file}")

    # Generate PaDEL 2D descriptors
    print("\nGenerating PaDEL 2D descriptors...")
    print("This takes 20-40 minutes...")
    output_csv = 'mao_padel_raw.csv'

    padeldescriptor(
        mol_dir=smiles_file,
        d_file=output_csv,
        descriptortypes=None,
        detectaromaticity=True,
        standardizenitro=True,
        standardizetautomers=True,
        threads=2,
        removesalt=True,
        log=True,
        fingerprints=False,
        d_2d=True,
        d_3d=False
    )
    print(f"Raw PaDEL descriptors saved.")

    # Load and preprocess
    print("\nLoading and preprocessing...")
    desc_df = pd.read_csv(output_csv)

    # Drop Name column
    if 'Name' in desc_df.columns:
        desc_df = desc_df.drop(columns=['Name'])

    print(f"Raw descriptors: {desc_df.shape[1]}")

    # Convert to numeric
    desc_df = desc_df.apply(pd.to_numeric, errors='coerce')

    # Remove >20% missing
    thresh = int(0.2 * len(desc_df))
    desc_df = desc_df.dropna(axis=1, thresh=len(desc_df)-thresh)
    print(f"After removing >20% NaN cols: {desc_df.shape[1]}")

    # Median imputation
    desc_df = desc_df.fillna(desc_df.median())

    # Remove zero variance
    variance = desc_df.var()
    desc_df = desc_df.loc[:, variance > 0]
    print(f"After removing zero-variance: {desc_df.shape[1]}")

    # Remove near-constant
    nunique = desc_df.nunique()
    desc_df = desc_df.loc[:, nunique > 1]
    print(f"After removing near-constant: {desc_df.shape[1]}")

    # Normalize
    scaler = MinMaxScaler()
    desc_arr = scaler.fit_transform(desc_df)
    desc_df = pd.DataFrame(desc_arr, columns=desc_df.columns)

    # Combine with labels
    final_df = desc_df.copy()
    final_df.insert(0, 'smiles', df['canonical_smiles'].values[:len(desc_df)])
    final_df.insert(0, 'label', df['label'].values[:len(desc_df)])

    n_features = final_df.shape[1] - 2
    n_samples  = final_df.shape[0]

    print(f"\nFinal shape : {final_df.shape}")
    print(f"Compounds   : {n_samples}")
    print(f"Features    : {n_features}")
    print(f"Balance     : {final_df['label'].sum()} active / "
          f"{(final_df['label']==0).sum()} inactive")

    final_df.to_csv('mao_padel_preprocessed.csv', index=False)
    print(f"\nSaved: mao_padel_preprocessed.csv")
    print("Ready for experiments with PaDEL descriptors.")

    # Cleanup temp file
    if os.path.exists(smiles_file):
        os.remove(smiles_file)