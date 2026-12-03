import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.stats import mannwhitneyu


here = Path(__file__).resolve().parent
root = Path("D:/MASQuant复现")
config = json.loads((root / "models/Qwen2.5-VL-3B-Instruct/preprocessor_config.json").read_text())
factor = config["patch_size"] * config["merge_size"]
assert factor == 28
answers = json.loads((here / "author-textvqa-fp16-full/samples.json").read_text("utf-8"))["textvqa_val"]
failed_ids = {json.loads(line)["doc_id"] for line in (here / "author-textvqa-fp16-full/failures.jsonl").read_text().splitlines()}
failed = {s["doc"]["question_id"]: s["doc_id"] in failed_ids for s in answers}
records = []
for file in sorted((root / "data/textvqa-val").glob("*.parquet")):
    for batch in pq.ParquetFile(file).iter_batches(batch_size=16, columns=["image_id","question_id","image_width","image_height","image"]):
        for item in batch.to_pylist():
            with Image.open(io.BytesIO(item["image"]["bytes"])) as im:
                w,h = im.size
                if im.getexif().get(274, 1) in (5,6,7,8):
                    w,h = h,w
            rw,rh = (max(1,round(v/factor))*factor for v in (w,h))
            if rw*rh < config["min_pixels"]:
                beta = math.sqrt(config["min_pixels"]/(w*h))
                rw,rh = (math.ceil(v*beta/factor)*factor for v in (w,h))
            elif rw*rh > config["max_pixels"]:
                beta = math.sqrt(w*h/config["max_pixels"])
                rw,rh = (math.floor(v/beta/factor)*factor for v in (w,h))
            assert config["min_pixels"] <= rw*rh <= config["max_pixels"]
            assert max(w,h) <= 200*min(w,h)
            records.append(dict(image=item["image_id"], qid=item["question_id"], width=w, height=h,
                                metadata_mismatch=(w,h)!=(item["image_width"],item["image_height"]),
                                rw=rw,rh=rh,tokens=rw*rh//(factor*factor), failed=failed[item["question_id"]]))
q = pd.DataFrame(records)
assert len(q) == q.qid.nunique() == len(failed) == 5000
assert q.groupby("image")[["failed","width","height","rw","rh"]].nunique().max().max() == 1
d = q.drop_duplicates("image").copy()
d["ratio"] = d[["width","height"]].max(axis=1)/d[["width","height"]].min(axis=1)
d["area_mp"] = d.width*d.height/1e6


def grouped(groups):
    out = []
    for label, subset in d.groupby(groups, observed=False):
        n, positives = len(subset), int(subset.failed.sum())
        if n:
            out.append(dict(group=str(label), n=n, failed=positives, rate_pct=round(100*positives/n,3),
                            token_range=[int(subset.tokens.min()),int(subset.tokens.max())]))
    return out


f, c = d[d.failed], d[~d.failed]
rng = np.random.default_rng(20261201)
def auc(x,y):
    return mannwhitneyu(x,y).statistic/(len(x)*len(y))
boot = [auc(rng.choice(f.tokens,len(f)),rng.choice(c.tokens,len(c))) for _ in range(1000)]
def grid(pop):
    return pop[["rw","rh"]].to_numpy(dtype=float)
cost = np.abs(np.log(grid(f)[:,None,:] / grid(c)[None,:,:])).sum(axis=2)
fi, ci = linear_sum_assignment(cost)
match = pd.DataFrame(dict(failed_image=f.image.to_numpy()[fi], control_image=c.image.to_numpy()[ci],
                          failed_grid_w=grid(f)[fi,0],failed_grid_h=grid(f)[fi,1],
                          control_grid_w=grid(c)[ci,0],control_grid_h=grid(c)[ci,1],
                          distance=cost[fi,ci]))
match.to_json(here/"image-grid-matched-controls.json",orient="records",indent=2)
digest = "".join(f"{r.qid} {r.tokens}\n" for r in q.sort_values("qid").itertuples())
server_digest = "9e216d4cabe928e81674529dc415c1215c53a4026dea3b50d6603d66e616ad6d"
assert hashlib.sha256(digest.encode()).hexdigest() == server_digest
summary = dict(n_images=len(d),nan_images=len(f),metadata_size_mismatch_questions=int(q.metadata_mismatch.sum()),
               grid_factor=factor,preprocessor_config=config,
               server_check={"qwen_vl_utils":"0.0.14","matching_smart_resize_questions":len(q),
                             "actual_Qwen2VLImageProcessor_confirmed_grid_samples":7,
                             "hash_join_keys":"sorted question_id and integer merged visual token count"},
               question_token_sha256=hashlib.sha256(digest.encode()).hexdigest(),
               token_distribution={"failed":f.tokens.quantile([0,.25,.5,.75,1]).tolist(),
                                   "success":c.tokens.quantile([0,.25,.5,.75,1]).tolist()},
               token_quartiles=grouped(pd.qcut(d.tokens,4,duplicates="drop")),
               raw_area_mp=grouped(pd.cut(d.area_mp,[0,.25,.5,.75,1,2,math.inf])),
               aspect=grouped(pd.cut(d.ratio,[.99,1.25,1.5,2,3,math.inf])),
               orientation=grouped(np.where(d.width>d.height,"landscape",np.where(d.width==d.height,"square","portrait"))),
               auc_larger_tokens_predict_nan=float(auc(f.tokens,c.tokens)),
               auc_stratified_bootstrap_95ci=np.quantile(boot,[.025,.975]).tolist(),
               min_cost_matching={"pairs":len(match),"exact_grid":int((match.distance==0).sum()),
                                  "max_distance":float(match.distance.max()),"metric":"sum_abs_log_width_height_ratio"},
               exceptions={"failed_with_fewer_tokens_than_success_median":int((f.tokens<c.tokens.median()).sum()),
                           "success_with_more_tokens_than_failed_max":int((c.tokens>f.tokens.max()).sum())})
(here/"image-grid-audit.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
print(json.dumps(summary,indent=2))
