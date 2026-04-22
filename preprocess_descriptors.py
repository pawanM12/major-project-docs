import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer

def preprocess(input_csv, output_csv, dataset_name):
    print(f"\n{'='*50}")
    print(f"  Preprocessing: {dataset_name}")
    print(f"{'='*50}")

    # ── 1. Load ───────────────────────────────────────────
    df = pd.read_csv(input_csv)
    print(f"  Input shape:  {df.shape[0]} compounds x {df.shape[1]} columns")

    # Separate label and smiles from descriptors
    labels = df['label'].values
    smiles = df['smiles'].values
    X = df.drop(columns=['label', 'smiles'])
    print(f"  Descriptor columns: {X.shape[1]}")

    # ── 2. Remove descriptors with >20% missing values ────
    threshold = 0.20
    missing_frac = X.isna().mean()
    X = X.loc[:, missing_frac <= threshold]
    print(f"  After removing >20% NaN cols: {X.shape[1]} descriptors")

    # ── 3. Remove zero-variance descriptors ───────────────
    variances = X.var()
    X = X.loc[:, variances > 0]
    print(f"  After removing zero-variance: {X.shape[1]} descriptors")

    # ── 4. Median imputation for remaining NaNs ───────────
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    print(f"  After median imputation — NaNs remaining: "
          f"{np.isnan(X_imputed).sum()}")

    # ── 5. Min-max normalization to [0, 1] ────────────────
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    # ── 6. Check class balance ────────────────────────────
    n_pos = labels.sum()
    n_neg = (labels == 0).sum()
    ratio = n_pos / len(labels)
    print(f"  Class balance — Positive: {n_pos} ({ratio*100:.1f}%) "
          f"| Negative: {n_neg} ({(1-ratio)*100:.1f}%)")
    if ratio < 0.35 or ratio > 0.65:
        print(f"  WARNING: Class imbalance detected — "
              f"report AUC alongside accuracy in paper")

    # ── 7. Build final dataframe and save ─────────────────
    desc_names = list(X.columns)
    out_df = pd.DataFrame(X_scaled, columns=desc_names)
    out_df.insert(0, 'label', labels)
    out_df.insert(1, 'smiles', smiles)

    out_df.to_csv(output_csv, index=False)

    print(f"\n  FINAL OUTPUT")
    print(f"  Shape: {out_df.shape[0]} compounds x "
          f"{out_df.shape[1]} columns")
    print(f"  Descriptors retained: {len(desc_names)}")
    print(f"  Saved to {output_csv}")

    return out_df.shape, len(desc_names)


if __name__ == '__main__':

    print("Starting preprocessing for all three datasets...")

    r1, d1 = preprocess(
        'chembl_egfr_descriptors.csv',
        'chembl_egfr_preprocessed.csv',
        'ChEMBL EGFR'
    )

    r2, d2 = preprocess(
        'b3db_descriptors.csv',
        'b3db_preprocessed.csv',
        'B3DB'
    )

    r3, d3 = preprocess(
        'ames_descriptors.csv',
        'ames_preprocessed.csv',
        'Ames Mutagenicity'
    )

    print(f"\n{'='*50}")
    print(f"  PREPROCESSING COMPLETE")
    print(f"{'='*50}")
    print(f"  ChEMBL EGFR : {r1[0]} compounds, {d1} descriptors")
    print(f"  B3DB        : {r2[0]} compounds, {d2} descriptors")
    print(f"  Ames        : {r3[0]} compounds, {d3} descriptors")
    print(f"{'='*50}")
    print(f"\n  Files saved:")
    print(f"  - chembl_egfr_preprocessed.csv")
    print(f"  - b3db_preprocessed.csv")
    print(f"  - ames_preprocessed.csv")