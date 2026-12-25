import json
from pathlib import Path

base_dir = Path("/homeB/wujiaheng/b0-recovery-1224/input-0/out")
base = [json.loads(x) for x in (base_dir / "per_question_scores.jsonl").read_text().splitlines()]
for name in ["aop16-0", "aop8-0", "aop16all-0"]:
    out = Path("/homeB/wujiaheng/b0-recovery-1224") / name
    rows = [json.loads(x) for x in (out / "per_question_scores.jsonl").read_text().splitlines()]
    assert [x["question_id"] for x in rows] == [x["question_id"] for x in base]
    assert len(rows) == len(base)
    res = {
        "n": len(rows),
        "base": 100 * sum(x["score"] for x in base) / len(base),
        "new": 100 * sum(x["score"] for x in rows) / len(rows),
        "better": sum(y["score"] > x["score"] for x, y in zip(base, rows)),
        "worse": sum(y["score"] < x["score"] for x, y in zip(base, rows)),
    }
    (out / "diagnostic-summary.json").write_text(json.dumps(res, indent=2))
    print(name, res)
