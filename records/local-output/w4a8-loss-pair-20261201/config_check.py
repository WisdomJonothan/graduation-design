import ast
from pathlib import Path
import json
root=Path.home()/'masquant-repro'
w=Path(__file__).parent
def args(p):
    log=next(p.glob('*/log_rank*'))
    line=next(l[l.index('Namespace('):] for l in log.read_text().splitlines() if 'Namespace(' in l)
    return {kv.arg:ast.literal_eval(kv.value) for kv in ast.parse(line,mode='eval').body.keywords}
a=args(root/'results/w4a8-work/training')
b=args(w/'training')
diff={k:[a.get(k),b.get(k)] for k in set(a)|set(b) if a.get(k)!=b.get(k)}
assert set(diff)=={'output_dir'}
(w/'config_verified.json').write_text(json.dumps({'control_train_args':a,'differing_args':diff,'source_patch':'loss.patch','gpu':2,'model':'Qwen2.5-VL-3B-Instruct','seed':2,'intervention':'train: vision_grad=1.0 (control: 0.5); SQNR initialization weights unchanged','evaluation_eos_bias':0},indent=2))
