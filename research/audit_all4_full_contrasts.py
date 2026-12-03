"""Compare the isolated-branch 4/4 change with five frozen full-task controls, on CPU."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from audit_native_splitq_group64 import (by_id, canonical, common_rescore, digest, get_mas,
                                         get_splitq, lines, load_scorers, read)


CONTROL = ("splitq_native88", "mas_high02", "mas_uniform05", "mas_fitted05", "mas_spectral05")
LABELS = ("SplitQ 原生隔离 8/8", "MAS 统一秩 .20", "MAS 统一秩 .05", "MAS 拟合秩 .05", "MAS 谱秩 .05")
TASKS = {"textvqa":"textvqa_val", "ocrbench":"ocrbench"}
SEED = 20261203
N_BOOT = 20000


def rank_outputs(dirs, approved, remote_prefix):
    merged = {"textvqa": {}, "ocrbench": {}}
    sources = {}
    for task, folder, part in dirs:
        path = folder/"samples.json"
        remote = f"/{remote_prefix}-{part}/"
        chosen, = [h for p,h in approved.items() if remote in p and p.endswith("/samples.json")]
        if digest(path) != chosen:
            raise ValueError(f"Different outcomes from the previous four-way audit: {path}")
        sources[str(path)] = chosen
        values = by_id(read(path)[TASKS[task]])
        if task == "textvqa":
            rows = by_id(lines(folder/"per_question_scores.jsonl"))
            if set(rows)!=set(values):
                raise ValueError(path)
        for i,row in values.items():
            oid = rows[i]["original_doc_id"] if task=="textvqa" else i
            if task=="textvqa" and (rows[i]["question_id"]!=row["doc"]["question_id"] or
                                    abs(rows[i]["score"]-row["exact_match"])>1e-9):
                raise ValueError(f"Native task ID or score drift in {folder}")
            if oid in merged[task]:
                raise ValueError(f"Overlapping MAS partitions: {oid}")
            merged[task][oid] = row
    return merged,sources


def splitq_all4(root, docs, scorers, native, report):
    src = read(root/"full-report.json")
    if (src["checkpoint_sha256"]!=report["checkpoint_sha256"] or src["failures_in_final_partitions"]!=0 or
            len(src["sources"])!=6 or src["independent_4_4_regression"] != {
                "questions":128,"all_question_ids_responses_scores_input_hashes_generation_output_ids_exact":True}):
        raise ValueError("Full 4/4 run lacks the expected checkpoint, complete partitions or 128-item exact regression")
    output = {}
    evidence = {}
    for task,original in TASKS.items():
        p = root/(original+"-full-scores.json")
        raw = read(p)
        if [r["original_doc_id"] for r in raw] != list(range(len(docs[task]))):
            raise ValueError(f"Missing, unaligned or repeated 4/4 input IDs in {p}")
        verified = []
        for i,(item,doc) in enumerate(zip(raw,docs[task])):
            if abs(item["native_score"]-native[task][i])>1e-9:
                raise ValueError(f"4/4 audit's native control differs at {task} {i}")
            if task == "textvqa":
                if item["question_id"] != doc["question_id"]:
                    raise ValueError(f"Wrong original question ID in {p}")
                val = scorers["textvqa_process_results"](copy.deepcopy(doc),[item["prediction"]])["exact_match"]
            else:
                val = scorers["ocrbench_process_results"](doc,[item["prediction"]])["ocrbench_accuracy"]["score"]
            if abs(val-item["score"])>1e-9:
                raise ValueError(f"Incorrect 4/4 score at {task} {i}")
            verified.append(val)
        scores = np.asarray(verified)
        if not np.isclose(100*scores.mean(),src["scores_percent"][original],rtol=0,atol=1e-8):
            raise ValueError(f"Aggregate mismatch: {task}")
        output[task] = scores
        evidence[task] = {"source":str(p),"sha256":digest(p),"matched_original_doc_ids":len(scores),
                          "common_rescore_matches":len(scores),"matched_native_per_item_scores":len(scores)}
    return output,evidence,src


def intervals(y, controls, groups):
    _,inv = np.unique(np.asarray(groups),return_inverse=True)
    sizes = np.bincount(inv)
    all_delta = np.stack([(y-controls[key])*100 for key in CONTROL],axis=1)
    numer = np.stack([np.bincount(inv,weights=col) for col in all_delta.T],axis=1)
    rng = np.random.default_rng(SEED)
    draws = np.empty((N_BOOT,len(CONTROL)))
    for i in range(0,N_BOOT,100):
        picked = rng.integers(len(sizes),size=(min(100,N_BOOT-i),len(sizes)))
        draws[i:i+len(picked)] = numer[picked].sum(1)/sizes[picked].sum(1)[:,None]
    result = {}
    for i,key in enumerate(CONTROL):
        d = all_delta[:,i]
        result[key] = {"gain_pp":float(d.mean()),"wins":int((d>1e-8).sum()),"losses":int((d< -1e-8).sum()),
                       "ties":int((abs(d)<=1e-8).sum())}
        for title,tail in (("pointwise_95ci_pp",.025),("within_task_bonferroni_99ci_pp",.005),
                           ("all_ten_bonferroni_99_5ci_pp",.0025)):
            result[key][title] = np.quantile(draws[:,i],[tail,1-tail]).tolist()
    return result


def write_summary(result, path):
    ln = ["SplitQ 隔离支路 W4A4 全量配对比较　2026-12-03",
          "同一底模、题号和评分。TextVQA 用官方十人答案一致性分，OCRBench 用官方字符串规则。得分和差均以百分点表示。",
          "以下均为 SplitQ 隔离 4/4 减去该行方法。区间依次为单项 95%、同任务五项 Bonferroni 99%、合并两任务十项 Bonferroni 99.5%。"]
    for task,label in (("textvqa","TextVQA"),("ocrbench","OCRBench")):
        t = result["tasks"][task]
        ln += ["",f"{label}　{t['n']} 题，{t['image_clusters']} 张图；SplitQ 隔离 4/4 得 {t['scores_pp']['splitq_all4']:.3f}。"]
        for key,name in zip(CONTROL,LABELS):
            row = t["all4_minus_control"][key]
            fields = []
            for k in ("pointwise_95ci_pp","within_task_bonferroni_99ci_pp","all_ten_bonferroni_99_5ci_pp"):
                a,b = row[k]
                fields.append(f"[{a:+.3f}, {b:+.3f}]")
            ln.append(f"{name}　得分 {t['scores_pp'][key]:.3f}　差 {row['gain_pp']:+.3f}　"
                      +"　".join(fields)+f"　逐题胜/平/负 {row['wins']}/{row['ties']}/{row['losses']}")
    ln += ["","使用同一次图像聚类配对自助抽样，20,000 次，seed 20261203。一次抽取整张图的全部题目，分子和题数同时累加。"
           "区间衡量固定模型在图像样本上的配对差，不含重新校准、随机种子和设备之间的变化。既有 MAS 主检验保持原口径。",
           "SplitQ 同一校准检查点仅将隔离支路从 W8A8 改成 W4A4，主支始终 W4A4，CWS/MAC 因子仍用 BF16。"
           "跨方法比较还包含补偿施加的模态、通道划分、变换、校准数据量与优化预算等差异。SplitQ 为 256 条、15 轮；"
           "上述 MAS 对照为 A8 拟合的平滑参数、分模态 group64 A4、128 条、2 轮。结果可以比较整个配置的表现。",
           "仅按七类语言解码器投影的紧密打包权重加 BF16 因子估算，SplitQ 隔离 4/4 为 1,890,958,320 字节，"
           "原生隔离 8/8 为 1,975,432,176 字节，MAS 高秩为 2,414,370,816 字节，三种 .05 方案均为 1,649,811,456 字节。"
           "若将两模态 order/inverse 均按独立 int64 表列账，MAS 索引的逻辑量为 26,836,992 字节。"
           "协议核查以真实 3B 的等权 A4 映射和 252 个 QuantLinear 在 CPU 运行 configure：216 个投影有不同顺序，36 个 down 投影复用。"
           "该路径对底层指针去重后占 20,496,384 字节。旧版 group_a4.install 未折叠相同表，历史各次运行的实际占用仍取决于各自实现。"
           "核算函数见 groupcal_modal128.py 中的 inspect_order 和 runtime_order_bytes。SplitQ 变换、索引、量化尺度、KV 缓存及其余模型组件等尚未统一计入。"]
    path.write_text("\n".join(ln)+"\n",encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("D:/MASQuant复现"),help="Local dataset and historical archive")
    p.add_argument("--all4-root",type=Path,required=True,help="Directory with 4/4 full-report and two full-scores files")
    p.add_argument("--output",type=Path,required=True,help="New .json path; paired Chinese .txt will be created")
    args = p.parse_args()
    if args.output.suffix!=".json" or args.output.exists() or args.output.with_suffix(".txt").exists():
        p.error("Use a new .json output path")
    stage = args.root/"results/server-author/20261203阶段结果"
    fixed = args.root/"results/server-author/20261202固定预算实验"
    scorers,fs = load_scorers(args.root/".deps/lmms_eval/tasks")
    docs,groups,parquet = canonical(args.root,read(fixed/"SplitQ/eval-snapshots.json"))
    approved = read(stage/"谱秩全量/cmc-four-methods-full-paired.json")["sources"]
    uniform_parts = [fixed/f"CMC-rank05-part{i}" for i in range(3)]+[stage/"CMC低秩全量/part3"]
    uniform,s1 = rank_outputs([("textvqa",f,f"text-part{i}") for i,f in enumerate(uniform_parts)]+[
        ("ocrbench",stage/"CMC低秩全量/ocrbench","ocrbench")],approved,"rank05-full")
    spectral,s2 = rank_outputs([("textvqa",stage/f"谱秩全量/spectral-full-text-part{i}",f"text-part{i}")
                               for i in range(4)]+[
        ("ocrbench",stage/"谱秩全量/spectral-full-ocrbench","ocrbench")],approved,"spectral-full")
    methods = {"splitq_native88":get_splitq(stage),"mas_high02":get_mas(stage,high=True),
               "mas_fitted05":get_mas(stage),"mas_uniform05":uniform,"mas_spectral05":spectral}
    by_method = {}
    audit = {}
    for key in CONTROL:
        by_method[key] = {}
        audit[key] = {}
        for task in TASKS:
            score,check = common_rescore(task,methods[key][task],docs[task],scorers)
            if (check["rescore_mismatch_vs_saved_per_item"] or check["raw_vs_filtered_prediction_diff"]
                    or check["reference_lists_equal_after_official_normalization"]!=len(score)):
                raise ValueError(f"Reference, decoder filtering, or scoring drift in {key} {task}")
            by_method[key][task] = score
            audit[key][task] = check
    all4,source,done = splitq_all4(args.all4_root,docs,scorers,by_method["splitq_native88"],
                                    read(stage/"SplitQ全量/report.json"))
    report = {"scope":"Retrospective whole-method contrasts. Existing registered tests are separate.",
              "family":{"controls_in_order":list(CONTROL),"tasks":list(TASKS),"endpoints":10,
                        "image_cluster_bootstrap_draws":N_BOOT,"seed":SEED,"common_draws_for_all_controls":True,
                        "intervals":"paired percentile, 95% pointwise; 99% within five contrasts in one task; "
                                    "99.5% per endpoint for ten contrasts across both tasks"},
              "provenance":{"code_sha256":digest(Path(__file__)), "common_helper_sha256":
                            digest(Path(__file__).with_name("audit_native_splitq_group64.py")),
                            "source_parquets":parquet,"official_scorers":fs,"uniform_and_spectral_source_hashes":{**s1,**s2},
                            "new_all4_vectors":source,"new_full_audit_sha256":digest(args.all4_root/"full-report.json"),
                            "new_full_fusion_hash":done["complete_partition_fusion_sha256"],
                            "new_full_runtime_hash":done["forward_runtime_weights_sha256"],
                            "exact_128_regression":done["independent_4_4_regression"],"full_failures":0},
              "cost_scope":"Logical tight packed W plus BF16 branch factors, 7 decoder projection families only. "
                           "Common/high precision modules, scales, SplitQ transforms and indices, cache and workspace excluded.",
              "bytes":{"splitq_all4":1890958320,"splitq_native88":1975432176,"mas_high02":2414370816,
                       "mas_uniform05":1649811456,"mas_fitted05":1649811456,"mas_spectral05":1649811456,
                       "mas_logical_four_int64_order_inverse_tables":26836992,
                       "mas_unique_cpu_storage_in_configure_witness":20496384},
              "mas_index_witness":{"scope":"Protocol-agent CPU test of actual configure closures, 252 QuantLinear, "
                                    "216 distinct order pairs, 36 identical down-projection orders shared. "
                                    "This is a specific implementation and A4-mapping witness, not a measurement of "
                                    "every historical MAS run; old group_a4.install need not fold equal tables.",
                                    "mapping":"20261203阶段结果/等权损失A4/mapping.pt",
                                    "mapping_sha256":"5dae669eca7dfbb81e5184e2c92838ab5e5f40d74e2be6ef602553038aea6f85",
                                    "source":"groupcal_modal128.py:inspect_order / runtime_order_bytes"},
              "rescore":audit,"tasks":{}}
    for task in TASKS:
        controls = {k:v[task] for k,v in by_method.items()}
        for key,v in controls.items():
            if any(methods[key][task][i]["arguments"][0]!=methods["splitq_native88"][task][i]["arguments"][0]
                   for i in range(len(v))):
                raise ValueError(f"Prompt mismatch in {key} {task}")
        report["tasks"][task] = {"n":len(all4[task]),"image_clusters":len(set(groups[task])),
                                 "scores_pp":{k:round(100*float(v.mean()),8) for k,v in
                                              {"splitq_all4":all4[task],**controls}.items()},
                                 "all4_minus_control":intervals(all4[task],controls,groups[task])}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    write_summary(report,args.output.with_suffix(".txt"))
    print(args.output,flush=True)


if __name__=="__main__":
    main()
