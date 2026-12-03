"""Image-cluster paired bootstrap for the frozen cross-bit TextVQA stopping experiment."""
import json
from pathlib import Path
import numpy as np

folder = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

docs = read(Path("D:/MASQuant复现/results/server-author/author-textvqa-bf16-full/samples.json"))["textvqa_val"]
experiments = [
    read(folder.parent/"full-a6-eos-20261130/results/full-a6-eos-final-audit-20261130.json")["rows"],
    read(folder.parent/"full-a8-eos-20261201/results/full-a8-eos-audit-20261130.json")["rows"],
]
clusters = {}
deltas = []
for i,d in enumerate(docs):
    doc = d["doc"]
    assert all(e[i]["question_id"] == doc["question_id"] for e in experiments)
    key = doc["image_id"] if "image_id" in doc else doc["flickr_original_url"]
    assert key
    gid = clusters.setdefault(key,len(clusters))
    deltas.append((gid, *(e[i]["score_biased"]-e[i]["score_original"] for e in experiments)))
raw = np.array(deltas)
which = raw[:,0].astype(int)
n = len(clusters)
totals = np.stack([np.bincount(which,weights=raw[:,j]) for j in (1,2)],axis=1)
sizes = np.bincount(which)
rng = np.random.default_rng(20261201)
values = []
for _ in range(100):
    sample = rng.integers(0,n,(100,n))
    gain = totals[sample].sum(axis=1) / sizes[sample].sum(axis=1)[:,None] * 100
    values.append(np.column_stack([gain,gain[:,1]-gain[:,0]]))
intervals = np.quantile(np.concatenate(values),[.025,.975],axis=0).T.tolist()
point = raw[:,1:].mean(axis=0)*100
report = dict(questions=len(docs),images=n,replicates=10000,seed=20261201,unit="image",
              endpoints={k:dict(estimate=float(estimate),percentile_95ci=ci) for k,estimate,ci in zip(
                  ["A6_gain_pp","A8_gain_pp","A8_minus_A6_gain_pp"],[*point,point[1]-point[0]],intervals)},
              both_bits_improved=int(((raw[:,1]>0)&(raw[:,2]>0)).sum()),
              scope="Conditional on the frozen model, selected decoding rule and TextVQA validation. CIs describe sample variation, not multiple model seeds.")
(folder/"eos-image-bootstrap.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
print(json.dumps(report,indent=2))
