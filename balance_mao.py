import pandas as pd

df = pd.read_csv('mao_clean.csv')
active   = df[df['label']==1]
inactive = df[df['label']==0]
n = len(active)
balanced = pd.concat([
    active,
    inactive.sample(n, random_state=42)
]).sample(frac=1, random_state=42).reset_index(drop=True)

print(f'Original : {len(df)} compounds  ({100*df["label"].mean():.1f}% active)')
print(f'Balanced : {len(balanced)} compounds  ({100*balanced["label"].mean():.1f}% active)')
print(f'Active   : {int(balanced["label"].sum())}')
print(f'Inactive : {int((balanced["label"]==0).sum())}')
balanced.to_csv('mao_balanced.csv', index=False)
print('Saved: mao_balanced.csv')