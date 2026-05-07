"""Generate Morgan fingerprints (radius=2, 1024 bits) from the SMILES already
present in the preprocessed CSVs. Saves npy + reports invalid count.
"""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')


def morgan_matrix(smiles_list, radius=2, n_bits=1024):
    fps = np.zeros((len(smiles_list), n_bits), dtype=np.uint8)
    invalid = []
    for i, smi in enumerate(smiles_list):
        if not isinstance(smi, str) or len(smi) == 0:
            invalid.append((i, smi))
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            invalid.append((i, smi))
            continue
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.uint8)
        from rdkit.DataStructs import ConvertToNumpyArray
        ConvertToNumpyArray(bv, arr)
        fps[i] = arr
    return fps, invalid


def run(name, csv_path, out_path):
    print(f'\n=== {name} ===')
    df = pd.read_csv(csv_path, usecols=['smiles', 'active'])
    print(f'Loaded {len(df)} rows from {csv_path}')
    fps, invalid = morgan_matrix(df['smiles'].tolist())
    n_total = len(df)
    n_invalid = len(invalid)
    pct_invalid = 100.0 * n_invalid / n_total
    print(f'Valid: {n_total - n_invalid}/{n_total}  Invalid: {n_invalid} ({pct_invalid:.3f}%)')
    print(f'Shape: {fps.shape}  dtype: {fps.dtype}')
    print(f'Sparsity (mean bit on): {fps.mean():.4f}')
    if n_invalid > 0:
        print('First few invalid:')
        for idx, smi in invalid[:5]:
            print(f'  row {idx}: {smi!r}')
    np.save(out_path, fps)
    print(f'Saved to {out_path}')
    return n_total, n_invalid


if __name__ == '__main__':
    b_total, b_inv = run('B3DB', 'b3db_preprocessed.csv', 'fp_b3db_morgan.npy')
    a_total, a_inv = run('Ames', 'ames_preprocessed.csv', 'fp_ames_morgan.npy')
    # 5% threshold check
    for name, total, inv in [('B3DB', b_total, b_inv), ('Ames', a_total, a_inv)]:
        pct = 100.0 * inv / total
        flag = 'STOP' if pct > 5 else 'OK'
        print(f'{name}: {pct:.3f}% invalid -> {flag}')
