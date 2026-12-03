import importlib.util
from pathlib import Path
import runpy
import sys
import types
name = "splitq.evaluation.qwen"
source = Path(importlib.util.find_spec(name).origin)
code = source.read_text()
condition = 'enabled=self.device.type == "cuda"'
assert code.count(condition) == 1
module = types.ModuleType(name)
module.__file__ = str(source)
module.__package__ = name.rpartition(".")[0]
exec(compile(code.replace(condition, 'enabled=self.device.type in ("cpu", "cuda")', 1), str(source), "exec"), module.__dict__)
sys.modules[name] = module
runpy.run_module("splitq.evaluate", run_name="__main__")
