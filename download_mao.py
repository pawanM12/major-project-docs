import urllib.request
import json
import pandas as pd
import time

def download_mao():
    print("Downloading MAO inhibitors from ChEMBL...")
    print("Target: CHEMBL2111425 (Monoamine oxidase A) + CHEMBL1951 (Monoamine oxidase B)")
    
    records = []
    
    targets = [
        ('CHEMBL2111425', 'MAO-A'),
        ('CHEMBL1951',    'MAO-B'),
    ]
    
    for chembl_id, name in targets:
        print(f"\nDownloading {name} ({chembl_id})...")
        offset = 0
        limit  = 1000
        while True:
            url = (
                f"https://www.ebi.ac.uk/chembl/api/data/activity?"
                f"target_chembl_id={chembl_id}"
                f"&standard_type=IC50"
                f"&relation=%3D"
                f"&assay_type=B"
                f"&limit={limit}&offset={offset}&format=json"
            )
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    data = json.loads(r.read())
                batch = data['activities']
                records.extend(batch)
                print(f"  {len(records)} records so far...", end='\r')
                if len(batch) < limit:
                    break
                offset += limit
                time.sleep(0.5)
            except Exception as e:
                print(f"  Error: {e}")
                break
        print(f"  {name} done.")

    print(f"\nTotal raw records: {len(records)}")
    df = pd.DataFrame(records)
    df = df[['molecule_chembl_id','canonical_smiles',
             'standard_value','standard_units']].copy()
    df = df.dropna(subset=['canonical_smiles','standard_value'])
    df = df[df['standard_units'] == 'nM']
    df = df.drop_duplicates(subset=['canonical_smiles'])
    df['standard_value'] = pd.to_numeric(df['standard_value'], errors='coerce')
    df = df.dropna(subset=['standard_value'])
    df = df[df['standard_value'] > 0]
    df['label'] = (df['standard_value'] <= 1000).astype(int)

    pos = int(df['label'].sum())
    neg = int((df['label']==0).sum())
    print(f"Clean compounds : {len(df)}")
    print(f"Active <=1000nM : {pos} ({100*pos/len(df):.1f}%)")
    print(f"Inactive>1000nM : {neg} ({100*neg/len(df):.1f}%)")

    df[['molecule_chembl_id','canonical_smiles','label']].to_csv(
        'mao_clean.csv', index=False)
    print("Saved: mao_clean.csv")

if __name__ == '__main__':
    download_mao()