import json
d = json.load(open('results_thdoa_lgb/b3db_results.json'))
sample = d['runs'][0]
print("sel_names type:", type(sample['sel_names']).__name__)
print("sel_names length:", len(sample['sel_names']))
print("First 5 names:", sample['sel_names'][:5])
print("n_features (matches len?):", sample['n_features'], "==", len(sample['sel_names']))
print("Run 0 auc:", sample['auc'])
top = sorted(d['runs'], key=lambda r: -r['auc'])[0]
print("\nBest run: auc =", top['auc'], "| n_features =", top['n_features'])
