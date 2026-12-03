"""Preselect one question per image before observing any W4A4 candidate scores."""
from pathlib import Path
import hashlib
import json
import random

root=Path(__file__).resolve().parent
docs=json.loads(Path("D:/MASQuant复现/results/server-author/author-textvqa-bf16-full/samples.json").read_text(encoding="utf-8"))["textvqa_val"]
development=set(range(1200))|set(random.Random(20261130).sample(range(1200,5000),128))
development.update(json.loads((root/"clip-plan.json").read_text())["original_doc_ids"])
def image_key(i):
    d=docs[i]["doc"]
    return d.get("image_id") or d["flickr_original_url"]
excluded={image_key(i) for i in development}
pool={}
for i,r in enumerate(docs):
    assert i==r["doc_id"]
    key=image_key(i)
    if key not in excluded:
        pool.setdefault(key,[]).append(i)
rng=random.Random(20261202)
indices=sorted(rng.choice(pool[key]) for key in rng.sample(sorted(pool),128))
assert len({image_key(i) for i in indices})==len(indices)==128
assert not {image_key(i) for i in indices}&excluded
plan=dict(seed=20261202,original_doc_ids=indices,question_ids=[docs[i]["doc"]["question_id"] for i in indices],
          image_ids=[image_key(i) for i in indices],eligible_images=len(pool),excluded_development_images=len(excluded),
          selection="Sample 128 images without replacement and one question per image. No answer or score used. Held out from previous W4A4 diagnostics, not from the A6/A8 full validation reports.",
          design="Compare frozen selected candidate to native MAS W4A4 with the same 252-layer coverage, author CMC budget, greedy decoding, EOS bias zero and max_new_tokens 128. Record failures as distinct events.",
          primary="Paired official TextVQA correctness, with per-image resampling; token length and first-token agreement are secondary.")
p=root/"image-disjoint-128-plan.json"
encoded=json.dumps(plan,indent=2).encode("utf-8")
if p.exists() and p.read_bytes()!=encoded:
    raise ValueError("Existing frozen plan differs")
p.write_bytes(encoded)
print(len(pool),len(excluded),hashlib.sha256(encoded).hexdigest())
