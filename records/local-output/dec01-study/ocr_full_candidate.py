"""Use the frozen author OCRBench adapter and task on a paired quantized candidate."""
import hashlib
import json
import pdb
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import torch
from author_eval import ROOT,evaluator,TaskManager
from models import LMMClass as adapter

def evaluate_model(model_path,model,output):
    data=ROOT/"data/ocrbench-test.parquet"
    source=ROOT/"评测源码/lmms_eval/tasks/ocrbench"
    wrapper=adapter.LMMClass(str(model_path),model)
    original=adapter.LMMClass.generate_until
    def abort():
        raise FloatingPointError("Nonfinite state in the author decoder")
    pdb.set_trace=abort
    context={}
    generate=model.generate
    def measured(*args,**kw):
        assert kw["eos_token_id"]==151645 and kw["max_new_tokens"]==128
        out=generate(*args,**kw)
        tokens=out[0,kw["input_ids"].shape[1]:].detach().cpu().tolist()
        with (output/"token_trace.jsonl").open("a") as stream:
            stream.write(json.dumps({"doc_id":context["doc_id"],"output_ids":tokens})+"\n")
        return out
    model.generate=measured
    def logged(self,requests):
        responses=[]
        with (output/"predictions.jsonl").open("x") as predictions,(output/"failures.jsonl").open("x") as failures:
            for req in requests:
                doc=int(req.args[3])
                context["doc_id"]=doc
                failure=None
                try:
                    response,=original(self,[req])
                except (FloatingPointError,torch.OutOfMemoryError) as error:
                    failure={"doc_id":doc,"error":type(error).__name__,"detail":str(error)}
                    failures.write(json.dumps(failure)+"\n")
                    failures.flush()
                    response=""
                    if isinstance(error,torch.OutOfMemoryError):
                        torch.cuda.empty_cache()
                predictions.write(json.dumps(dict(doc_id=doc,prediction=response,failure=failure))+"\n")
                predictions.flush()
                responses.append(response)
        return responses
    adapter.LMMClass.generate_until=logged
    with TemporaryDirectory(dir=output) as directory:
        tasks=Path(directory)
        name="ocrbench.yaml"
        old="dataset_path: echo840/OCRBench\ndataset_kwargs:\n  token: True"
        local="dataset_path: parquet\ndataset_kwargs:\n  data_files:\n    test: "+json.dumps(str(data))
        template=(source/name).read_text()
        assert template.count(old)==1
        (tasks/name).write_text(template.replace(old,local))
        shutil.copyfile(source/"utils.py",tasks/"utils.py")
        result=evaluator.simple_evaluate(model=wrapper,tasks=["ocrbench"],num_fewshot=0,batch_size=1,
                    limit=None,gen_kwargs="max_new_tokens=128",log_samples=True,
                    task_manager=TaskManager(include_path=str(tasks),include_defaults=False),
                    cli_args=SimpleNamespace(output_path=str(output),process_with_media=False))
    samples=result.pop("samples")
    assert sorted(int(row["doc_id"]) for row in samples["ocrbench"])==list(range(1000))
    result["execution"]={"task_sha256":hashlib.sha256(template.encode()).hexdigest(),"model":str(model_path),
                         "dtype":str(model.dtype),"max_new_tokens":128,"eos_bias":0}
    for name,content in [("samples",samples),("summary",result)]:
        (output/(name+".json")).write_text(json.dumps(content,default=str,ensure_ascii=False))
    print(result["results"],flush=True)
