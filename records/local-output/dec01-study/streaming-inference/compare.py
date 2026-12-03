import argparse
import json
from pathlib import Path
import torch

parser=argparse.ArgumentParser()
parser.add_argument("run",type=Path)
a=parser.parse_args()
r,c=[a.run/group for group in ("reference","candidate")]
def metadata(d,k): return json.loads((d/k).read_text())
rs,cs=(metadata(d,"summary.json") for d in (r,c))
assert rs["samples"]==cs["samples"] and rs["board"]==cs["board"]
fingerprints_match=metadata(r,"fingerprints.json")==metadata(c,"fingerprints.json")
values=[]
for i in rs["samples"]:
    x,y=[torch.load(d/f"sample-{i}.pt",weights_only=True,map_location="cpu") for d in (r,c)]
    assert x["input_hash"]==y["input_hash"]
    assert set(x["prefill_layers"])==set(y["prefill_layers"])
    same_ids=torch.equal(x["ids"],y["ids"])
    same_logits=torch.equal(x["logits"],y["logits"])
    maxdiff=None
    if x["logits"].shape==y["logits"].shape:
        maxdiff=float((x["logits"].float()-y["logits"].float()).abs().max())
    bad=[k for k in x["prefill_layers"] if not torch.equal(x["prefill_layers"][k],y["prefill_layers"][k])]
    values.append(dict(sample=i,reference_tokens=len(x["ids"]),candidate_tokens=len(y["ids"]),
                       exact_ids=same_ids,exact_logits=same_logits,max_abs_logit_difference=maxdiff,
                       unequal_prefill_layers=bad))
ok=fingerprints_match and all(v["exact_ids"] and v["exact_logits"] and not v["unequal_prefill_layers"] for v in values)
report=dict(passed=ok,all_projection_hashes_exact=fingerprints_match,rows=values,
            reference_mib=rs["usage_mib"],candidate_mib=cs["usage_mib"])
(a.run/"comparison.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
if not ok: raise SystemExit(1)
