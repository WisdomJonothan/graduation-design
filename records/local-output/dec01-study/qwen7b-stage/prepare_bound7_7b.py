"""Port the frozen 3B bound+rotation recipe to the 7B decoder and single-card budget."""
from pathlib import Path
import hashlib
import shutil
import re


def verified_text(path, digest):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest, path
    return raw.decode()


def replace(text, before, after, n=1):
    if text.count(before) != n:
        raise ValueError("Unexpected frozen-source anchor: " + before)
    return text.replace(before, after)


def main():
    work = Path(__file__).resolve().parent
    study = work / "bound7"
    study.mkdir(exist_ok=True)
    frozen = Path("/homeB/wujiaheng/masquant-rotation-bound7-calA4-20261201")
    layers = 28
    prep = verified_text(frozen / "prepare.py", "94282df65eac6303777bd240182bab919095c61bb55db5a3e7299384af37fe78")
    # Only reuse the scale bounding step. Adapt the already-frozen evaluation/build code below.
    prep = prep[:prep.index('src = (root/"rotation_joint.py")')]
    prep = replace(prep, '(root/"results/w4a4-work/training")', '(work.parent/"training")')
    prep = replace(prep, "assert len(rows) == 432", f"assert len(rows) == {layers*6*2}")
    (study / "prepare.py").write_text(prep)
    source = verified_text(frozen / "rotation_bounded.py", "5bee17d45dee12bc1b3daf37c9784ee83895a94db9611f9f4576ddb7e8003995")
    old_scales = re.search(r"'(/homeC/[^']+/mas_parameters.pth)'", source).group(0)
    source = replace(source, old_scales, 'next((work.parent/"training").rglob("mas_parameters.pth"))', 2)
    source = replace(source, "root/'models/Qwen2.5-VL-3B-Instruct'", "work.parent/'Qwen2.5-VL-7B-Instruct'")
    source = replace(source, "qwen2.5-vl-3b", "qwen2.5-vl-7b")
    source = replace(source, "range(36)", "range(28)")
    source = replace(source, "216", "168", 3)
    source = replace(source, "len(mods)==252", "len(mods)==196")
    source = replace(source, "   m.rotation_mode='quant'", """   m.__dict__['original_weight_cpu']=m.weight.detach().to('cpu',copy=True)
   m.weight=m.weight.new_empty(0)
   m.rotation_mode='quant'""")
    source = replace(source, "linear(x,self.weight,self.bias)", "linear(x,self.original_weight_cpu.to(x),self.bias)")
    source = replace(source, "rotated(self.weight*scale", "rotated(self.original_weight_cpu.to(x)*scale")
    source = replace(source, " from quantize.int_linear import QuantLinear",
                     " from quantize.int_linear import QuantLinear\n from loader7b import install_shells\n"
                     " import quantize.infer_quant\n quantize.infer_quant.mas_quantize_model=install_shells")
    # Use the exact source-image manifest and scoring harness of the 7B native run.
    source = replace(source, "from clip_holdout_eval import evaluate_model", "from textvqa_by_manifest import evaluate_model")
    source = replace(source, "evaluate_model(str(modelpath),model,out,32)",
                     "(out/'evaluation-plan.json').write_bytes(Path(os.environ['STUDY_QUESTION_PLAN']).read_bytes())\n"
                     "  evaluate_model(str(modelpath),model,out,128)")
    compile(source, str(study / "rotation_bounded.py"), "exec")
    (study / "rotation_bounded.py").write_text(source)
    verified_text(frozen / "rotation_probe.py", "d9f3bbefee15f7c92612972fe2980e0d3fe4320bc6e247a2fdb7f1c94b965d7f")
    shutil.copyfile(frozen / "rotation_probe.py", study / "rotation_probe.py")
    shutil.copyfile(work / "loader7b.py", study / "loader7b.py")


if __name__ == "__main__":
    main()
