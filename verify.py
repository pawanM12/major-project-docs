import json
d = json.load(open('results_thdoa_lgb/b3db_results.json'))
print("Type:", type(d).__name__)
if isinstance(d, dict):
    print("Top keys:", list(d.keys()))
    runs = d.get('runs', d.get('results', None))
else:
    runs = d
print("Num runs:", len(runs) if runs else "??")
sample = runs[0] if runs else None
if sample:
    print("Run keys:", list(sample.keys()))
    feat_key = next((k for k in sample.keys() if any(s in k.lower() for s in ['feat','sel','mask','idx'])), None)
    print("Feature key found:", feat_key)
    if feat_key:
        feats = sample[feat_key]
        print("Sample features type:", type(feats).__name__, "len:", len(feats) if hasattr(feats,'__len__') else "scalar")
        print("First few:", list(feats)[:5] if hasattr(feats,'__iter__') else feats)
