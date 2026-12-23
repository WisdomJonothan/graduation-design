import hashlib
import json
from pathlib import Path
import sys

work = Path(sys.argv[1]).resolve()
protocol = work.parent
archive = protocol.parent
old = {
    'seed2': (archive / 'seed2-matched-20261212/textvqa-1000', 'out-'),
    'seed3': (archive / 'textvqa-seed3-1000', 'out-v2-'),
}
keys = ('original_doc_ids', 'question_ids', 'image_ids')

def read(path):
    return json.loads(path.read_text())

def write(path, payload):
    with path.open('x') as stream:
        json.dump(payload, stream, indent=2)
        stream.write('\n')

target = read(protocol / 'experiment-2-frozen1000.json')
frozen = {str(row[1]): row for row in zip(*(target[k] for k in keys), strict=True)}
keep = set(read(protocol / 'clean-membership.json')['repeat_retained'])
assert len(keep) == 824 and keep <= frozen.keys() and len(frozen) == 1000
extra = sorted((row for qid,row in frozen.items() if qid not in keep))
assert len(extra) == 176
for seed, (prior, prefix) in old.items():
    prior_plan = read(prior / 'plan.json')
    prior_index = {str(row[1]): row for row in zip(*(prior_plan[k] for k in keys), strict=True)}
    assert prior_index.keys() & frozen.keys() == keep
    assert all(prior_index[qid][:2] == frozen[qid][:2] for qid in keep)
    source = read(prior / 'registered.json')
    assert source['plan_sha256'] == hashlib.sha256((prior / 'plan.json').read_bytes()).hexdigest()
    stage = work / seed
    stage.mkdir(exist_ok=True)
    write(stage / 'plan.json', {k: list(column) for k, column in zip(keys, zip(*extra))})
    write(stage / 'registered.json', {**source, 'source_directory': str(prior),
        'source_prefix': prefix, 'scope': '176 missing questions from frozen 1000',
        'plan_sha256': hashlib.sha256((stage / 'plan.json').read_bytes()).hexdigest()})
    for arm, record in source['arms'].items():
        for key in ('scales','cmc','mapping'):
            assert Path(record[key]).is_file(), (seed,arm,key)
    print(seed, '824 reusable, 176 new', flush=True)

