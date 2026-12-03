from pathlib import Path

source = Path("eval_eos_random128.py").read_text()
source = source.replace('"eos-random128-"+os.environ[\'EOS_BIAS\']',
                        '"eos-validation96-"+os.environ[\'MODEL_GROUP\']+"-"+os.environ[\'EOS_BIAS\']')
source = source.replace('assert limit==128', 'assert limit==96')
source = source.replace('random.Random(20261130).sample(range(1200,total),128))',
                        'random.Random(20261130).sample(range(1200,total),128))[32:]')
source = source.replace('len(set(question_ids))==128', 'len(set(question_ids))==96')
start = source.index('            changed=[n for n,m in modules')
end = source.index('            original_generate=', start)
source = source[:start]+'''            assert os.environ['MODEL_GROUP']=='a6'
            assert len(modules)==252 and sum(m.Lv is not None for _,m in modules)==216
            assert all(m.act_quantizer.n_bits==6 and m.weight_quantizer.n_bits==4 for _,m in modules)
'''+source[end:]
start = source.index('            (output/"probe_metadata.json").write_text')
end = source.index('            return evaluate_model', start)
source = source[:start]+'''            (output/"probe_metadata.json").write_text(json.dumps({
                "activation_bits":6,"weight_bits":4,"CMC_count":216,
                "scope":"Matched original W4A6 calibration and CMC; EOS bias comparison on fixed96 validation questions"
            },indent=2))
'''+source[end:]
compile(source, "eval_eos_validation96.py", "exec")
Path("eval_eos_validation96.py").write_text(source)
shell = Path("run_eos_random128.sh").read_text()
shell = shell.replace("eval_eos_random128.py", "eval_eos_validation96.py")
shell = shell.replace("--limit 128", "--limit 96").replace("w4a4-work", "w4a6-work").replace("--abits 4", "--abits 6")
shell = shell.replace("--variant w4a4-all-noact-probe", '--variant "${PROBE_VARIANT:-w4a4-all-noact-probe}"')
shell = shell.replace('eos-random128-${EOS_BIAS}-inference', 'eos-validation96-${MODEL_GROUP}-${EOS_BIAS}-inference')
Path("run_eos_validation96.sh").write_text(shell)
