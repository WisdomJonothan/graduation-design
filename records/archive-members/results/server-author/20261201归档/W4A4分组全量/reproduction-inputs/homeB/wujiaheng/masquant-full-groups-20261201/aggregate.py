import hashlib
import json
import time
from itertools import combinations
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from group_worker import project,root,read,methods

def prepare():
    text = [r for p in sorted((project/"data/textvqa-val").glob("validation-*-of-00003.parquet"))
            for r in pq.read_table(p,columns=["image_id","question_id"]).to_pylist()]
    ocr = [hashlib.sha256(r["image"]["bytes"]).hexdigest()
           for batch in pq.ParquetFile(project/"data/ocrbench-test.parquet").iter_batches(batch_size=8,columns=["image"])
           for r in batch.to_pylist()]
    assert (len(text),len(ocr))==(5000,1000)
    return {"textvqa":[r["image_id"] for r in text],"ocrbench":ocr}, [r["question_id"] for r in text]

def paired(delta,images):
    _,inv=np.unique(images,return_inverse=True)
    counts=np.bincount(inv)
    sums=np.bincount(inv,weights=delta)
    rng=np.random.default_rng(20261201)
    draws=[]
    for _ in range(200):
        indices=rng.integers(0,len(counts),size=(100,len(counts)))
        draws.extend(100*sums[indices].sum(axis=1)/counts[indices].sum(axis=1))
    return {"gain_pp":100*float(np.mean(delta)),"wins":int(sum(delta>0)),"losses":int(sum(delta<0)),
            "image_bootstrap_95ci_pp":np.quantile(draws,[.025,.975]).tolist(),
            "within_task_three_comparisons_98_333ci_pp":np.quantile(draws,[.05/6,1-.05/6]).tolist()}

def load_scores(t,folder,questions):
    if t["task"]=="ocrbench":
        rows=sorted(read(folder/"samples.json")["ocrbench"],key=lambda r:r["doc_id"])
        assert [r["doc_id"] for r in rows]==list(range(1000))
        values=[r["ocrbench_accuracy"]["score"] for r in rows]
        official=read(folder/"summary.json")["results"]["ocrbench"]["ocrbench_accuracy,none"]
    else:
        rows=[json.loads(line) for line in (folder/"per_question_scores.jsonl").read_text().splitlines()]
        assert all(r["question_id"]==questions[r["original_doc_id"]] for r in rows)
        values=[r["score"] for r in rows]
        official=read(folder/"summary.json")["results"]["textvqa_val"]["exact_match,none"]
    assert np.isclose(np.mean(values),official)
    return values

def main():
    images,questions=prepare()
    print({k:(len(v),len(set(v))) for k,v in images.items()},flush=True)
    tasks=read(root/"registered.json")["tasks"]
    while True:
        for dataset,ids in images.items():
            target=root/(dataset+"-full-paired.json")
            if target.exists(): continue
            selected=[t for t in tasks if t["task"]==dataset]
            if any(not (root/(t["name"]+".done")).exists() for t in selected): continue
            vectors={method:[] for method in methods}
            for t in selected:
                folder=Path(read(root/(t["name"]+".done"))["target"])
                vectors[t["method"]].extend(load_scores(t,folder,questions))
            assert all(len(v)==len(ids) for v in vectors.values())
            result={"dataset":dataset,"n":len(ids),"images":len(set(ids)),
                    "scores":{m:100*np.mean(v) for m,v in vectors.items()},
                    "paired":{b+" vs "+a:paired(np.subtract(vectors[b],vectors[a]),ids) for a,b in combinations(methods,2)},
                    "bootstrap":{"replications":20000,"unit":"image_id (TextVQA), SHA256 encoded image bytes (OCRBench)",
                    "seed":20261201,"scope":"Full evaluation, includes previously studied diagnostic examples."}}
            temp=target.with_suffix(".tmp")
            temp.write_text(json.dumps(result,indent=2))
            temp.replace(target)
        if all((root/(d+"-full-paired.json")).exists() for d in images): return
        if any(root.glob("*.failed")): print("A scheduled task needs attention",flush=True)
        time.sleep(120)

if __name__=="__main__": main()
