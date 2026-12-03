import runpy
from pathlib import Path
from author_eval import evaluate_model

import main


def evaluate(llm, args, logger):
    return evaluate_model(args.model, llm.model, label="w4a8")


main.evaluate = evaluate
runpy.run_path(str(Path(__file__).parent / "author/masquant/infer_mas.py"), run_name="__main__")
