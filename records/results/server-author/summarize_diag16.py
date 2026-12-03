import json
from pathlib import Path
from statistics import median
root=Path(__file__).resolve().parent/"results/w4a4-diagnosis16"
summary={}
for variant in ("bf16","bf16-sdpa","w4a8","w4a6","w4a4"):
    files=list(root.glob(variant+"-sample-*.json"))
    data=[json.loads(p.read_text()) for p in files]
    layers={}
    for layer in range(36):
        for modality in ("vision","text"):
            rows=[r for d in data for r in d["layers"] if r["layer"]==layer and r["modality"]==modality]
            if rows:
                layers[f"{layer}:{modality}"]={"median_relative_rmse":median(r["relative_rmse"] for r in rows),"median_cosine":median(r["cosine"] for r in rows)}
    local={}
    for d in data:
        for r in d.get("local_replay",[]):
            local.setdefault(r["name"]+":"+r["modality"],[]).append(r)
    operators={k:{metric:median(r[metric] for r in rows) for metric in ("train_vs_float","infer_vs_float","no_cmc_vs_float","infer_vs_train","scale_abs_min","scale_nonpositive")} for k,rows in local.items()}
    summary[variant]={"completed_samples":len(files),"layers":layers,"operators":operators}
(root/"summary.json").write_text(json.dumps(summary,indent=2))
for v,d in summary.items():
    print(v,d["completed_samples"],{k:r["median_relative_rmse"] for k,r in d["layers"].items() if k in ("0:vision","1:vision","2:vision")})
