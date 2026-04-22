import pandas as pd
import numpy as np
from rdkit import Chem
from mordred import Calculator, descriptors
import time

calc = Calculator(descriptors, ignore_3D=True)
desc_names = [str(d) for d in calc.descriptors]

def compute_descriptors(input_csv, output_csv, dataset_name):
    print(f"\n{'='*50}")
    print(f"  Processing: {dataset_name}")
    print(f"{'='*50}")

    df = pd.read_csv(input_csv)
    print(f"  Compounds loaded: {len(df)}")

    mols = []
    valid_indices = []
    invalid_count = 0

    for i, smi in enumerate(df['smiles']):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            mols.append(mol)
            valid_indices.append(i)
        else:
            invalid_count += 1

    print(f"  Valid molecules:  {len(mols)}")
    print(f"  Invalid SMILES:  {invalid_count} (dropped)")

    df_valid = df.iloc[valid_indices].reset_index(drop=True)

    # Compute one molecule at a time — bypasses multiprocessing entirely
    print(f"  Computing descriptors molecule by molecule...")
    print(f"  Progress update every 500 molecules.")
    start = time.time()

    rows = []
    for i, mol in enumerate(mols):
        result = calc(mol)
        rows.append([v if not isinstance(v, Exception) else np.nan for v in result])
        if (i + 1) % 500 == 0:
            elapsed = time.time() - start
            remaining = (elapsed / (i + 1)) * (len(mols) - i - 1)
            print(f"  {i+1}/{len(mols)} done | "
                  f"elapsed: {elapsed/60:.1f}min | "
                  f"remaining: {remaining/60:.1f}min")

    elapsed = time.time() - start
    print(f"  Completed in {elapsed/60:.1f} minutes")

    # Build dataframe
    desc_df = pd.DataFrame(rows, columns=desc_names)

    # Coerce to numeric BEFORE inserting label/smiles
    desc_df = desc_df.apply(pd.to_numeric, errors='coerce')

    desc_df.insert(0, 'label', df_valid['label'].values)
    desc_df.insert(1, 'smiles', df_valid['smiles'].values)

    n_nan_cols = desc_df.iloc[:, 2:].isna().any().sum()
    print(f"  Descriptors with any NaN: {n_nan_cols} out of 1613")

    desc_df.to_csv(output_csv, index=False)
    print(f"  Saved to {output_csv}")
    print(f"  Final shape: {desc_df.shape[0]} compounds x {desc_df.shape[1]} columns")

    return desc_df.shape


if __name__ == '__main__':

    print("Starting descriptor generation for all three datasets...")
    print("Expected total time: 40-90 minutes (single core, no multiprocessing).")
    print("You will see progress updates every 500 molecules.")

    shape1 = compute_descriptors(
        'chembl_egfr_clean.csv',
        'chembl_egfr_descriptors.csv',
        'ChEMBL EGFR'
    )

    shape2 = compute_descriptors(
        'b3db_clean.csv',
        'b3db_descriptors.csv',
        'B3DB'
    )

    shape3 = compute_descriptors(
        'ames_clean.csv',
        'ames_descriptors.csv',
        'Ames Mutagenicity'
    )

    print(f"\n{'='*50}")
    print(f"  DESCRIPTOR GENERATION COMPLETE")
    print(f"{'='*50}")
    print(f"  ChEMBL EGFR : {shape1[0]} compounds x {shape1[1]} columns")
    print(f"  B3DB        : {shape2[0]} compounds x {shape2[1]} columns")
    print(f"  Ames        : {shape3[0]} compounds x {shape3[1]} columns")
    print(f"{'='*50}")
    print(f"\n  Files saved:")
    print(f"  - chembl_egfr_descriptors.csv")
    print(f"  - b3db_descriptors.csv")
    print(f"  - ames_descriptors.csv")