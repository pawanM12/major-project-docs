import pandas as pd
import numpy as np
from rdkit import Chem
from mordred import Calculator, descriptors
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

if __name__ == '__main__':

    print("="*55)
    print("DHFR Descriptor Generation + Preprocessing")
    print("="*55)

    df = pd.read_csv('dhfr_clean.csv')
    print(f"\nLoaded: {len(df)} compounds")
    print(f"Class balance: {df['label'].sum()} active / "
          f"{(df['label']==0).sum()} inactive")

    print("\nValidating SMILES...")
    valid_rows = []
    for i, smi in enumerate(df['canonical_smiles']):
        try:
            mol = Chem.MolFromSmiles(str(smi))
            if mol is not None:
                valid_rows.append(i)
        except:
            pass
    df = df.iloc[valid_rows].reset_index(drop=True)
    print(f"Valid molecules: {len(df)}")

    print("\nGenerating Mordred descriptors (20-40 min)...")
    print("Using single process to avoid macOS multiprocessing issue...")
    calc = Calculator(descriptors, ignore_3D=True)
    mols = [Chem.MolFromSmiles(s) for s in df['canonical_smiles']]

    # nproc=1 disables multiprocessing — fixes the macOS error
    desc_df = calc.pandas(mols, nproc=1)
    print(f"Raw descriptors: {desc_df.shape[1]}")

    print("\nPreprocessing...")
    desc_df = desc_df.apply(pd.to_numeric, errors='coerce')

    thresh = int(0.2 * len(desc_df))
    desc_df = desc_df.dropna(axis=1, thresh=len(desc_df)-thresh)
    print(f"After removing >20% NaN cols: {desc_df.shape[1]}")

    desc_df = desc_df.fillna(desc_df.median())

    variance = desc_df.var()
    desc_df = desc_df.loc[:, variance > 0]
    print(f"After removing zero-variance: {desc_df.shape[1]}")

    nunique = desc_df.nunique()
    desc_df = desc_df.loc[:, nunique > 1]
    print(f"After removing near-constant: {desc_df.shape[1]}")

    scaler = MinMaxScaler()
    desc_arr = scaler.fit_transform(desc_df)
    desc_df = pd.DataFrame(desc_arr, columns=desc_df.columns)

    final_df = desc_df.copy()
    final_df.insert(0, 'smiles', df['canonical_smiles'].values)
    final_df.insert(0, 'label', df['label'].values)

    n_features = final_df.shape[1] - 2
    n_samples = final_df.shape[0]

    print(f"\nFinal dataset shape: {final_df.shape}")
    print(f"Compounds : {n_samples}")
    print(f"Features  : {n_features}")
    print(f"Balance   : {final_df['label'].sum()} active / "
          f"{(final_df['label']==0).sum()} inactive")
    print(f"Ratio     : {n_features}/{n_samples} = "
          f"{n_features/n_samples:.2f}x "
          f"{'>>> HIGH DIMENSIONAL' if n_features > n_samples else 'standard'}")

    final_df.to_csv('dhfr_preprocessed.csv', index=False)
    print(f"\nSaved: dhfr_preprocessed.csv")
    print("Done.")