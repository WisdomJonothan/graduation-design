"""Paired offline validation of the release example's 10% evaluation setting."""
import json
from pathlib import Path
from statistics import mean

folder = Path(__file__).resolve().parent
data = folder.parent
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

bf16 = read(Path("D:/MASQuant复现/results/server-author/author-textvqa-bf16-full/samples.json"))["textvqa_val"]
a8 = read(data/"full-a8-eos-20261201/results/full-a8-eos-audit-20261130.json")["rows"]
a6 = read(data/"full-a6-eos-20261130/results/full-a6-eos-final-audit-20261130.json")["rows"]
assert len(bf16) == len(a6) == len(a8) == 5000
for i, (floating, six, eight) in enumerate(zip(bf16,a6,a8)):
    assert floating["doc_id"] == six["doc_id"] == eight["doc_id"] == i
    assert floating["doc"]["question_id"] == six["question_id"] == eight["question_id"]
scores = dict(bf16=[r["exact_match"] for r in bf16], w4a8=[r["score_original"] for r in a8],
              w4a6=[r["score_original"] for r in a6])
result = {k:{"first_500":round(mean(v[:500])*100,4),"full_5000":round(mean(v)*100,4)} for k,v in scores.items()}
report = {"scores":result,"questions_verified":len(bf16),"prompt_example":bf16[0]["arguments"],
          "scope":"Report a validation-prefix diagnostic. The published table does not identify its exact question IDs."}
(folder/"textvqa-prefix-audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
print(json.dumps(result))
