from pathlib import Path
p=Path('ocr18.py').read_text()
p=p.replace('import ocr_full_candidate as formal',"""helper=Path(__file__).resolve().parents[2]/'docvqa-seed3-226'
sys.path.insert(0,str(helper))
import docvqa_eval as formal
assert Path(formal.__file__).resolve()==helper/'docvqa_eval.py'
data_dir=helper/'data'""")
p=p.replace("variant=a.output.name.split('-')[0]","variant=a.output.name.split('-')[0].replace('doc','ocr')").replace('def traced(model_path,model,out):','def traced(model_path,model,out,data):').replace('    assert n==1000','    assert data==data_dir and n==226').replace('assert n in (286,1000)','n=len(json.loads((data_dir/"plan.json").read_text())["question_ids"])\nassert n==226')
p=p.replace('original(model_path,model,out)','original(model_path,model,out,data)').replace("'--dataset','ocrbench'","'--dataset','docvqa','--docvqa',str(data_dir)").replace("'12800'","'22000'").replace('with patch.object(formal,\'evaluate_model\',traced),','with patch.object(formal,"content_loss",lambda *args:None),patch.object(formal,"evaluate_model",traced),')
p=p.replace("r=json.loads((a.output/'summary.json').read_text())['results']['ocrbench']","""metrics=json.loads((a.output/'summary.json').read_text())
metrics['execution']['answer_likelihood']='omitted for generation-only assessment'
(a.output/'summary.json').write_text(json.dumps(metrics,indent=2))
r=metrics['results']['docvqa_val']
samples=json.loads((a.output/'samples.json').read_text())['docvqa_val']
assert [x['doc']['questionId'] for x in samples]==json.loads((data_dir/'plan.json').read_text())['question_ids']
assert abs(sum(x['anls'] for x in samples)/n-r['anls,none'])<1e-8""").replace('range(1000)','range(n)').replace('variant=variant,n=1000','variant=a.output.name.split("-")[0],n=n')
compile(p,'doc18.py','exec')
Path('doc18.py').write_text(p)
q=Path('retry18.sh').read_text().replace('entry=retry18','''while pgrep -u "$USER" -f '^bash retry18[.]sh ' >/dev/null;do sleep 30;done
entry=doc18''').replace('^retry(','^doc(')
Path('doc18.sh').write_text(q)
