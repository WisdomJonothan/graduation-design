"""Route TextVQA shards with long prompts to cards with verified memory headroom."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import time

from queue_full_budget import GROUPS, WORK, claim, free_memory, run_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", nargs="+")
    args = parser.parse_args()
    specs = {r["label"]: r for r in json.loads((WORK / "full-registered.json").read_text())["tasks"]}
    with ExitStack() as held:
        protected = []
        for label in args.labels:
            spec = specs[label]
            assert spec["task"] == "textvqa" and label.endswith(("text-part0", "text-part1"))
            slot = (WORK / f"{label}.lock").open("a")
            if claim(slot) and not (WORK / f"{label}.done").exists():
                held.enter_context(slot)
                protected.append((slot, spec))
            else:
                slot.close()
        print("High-memory TextVQA shards:", [spec["label"] for _, spec in protected], flush=True)
        with ThreadPoolExecutor(max_workers=max(1, len(protected))) as pool:
            jobs = [pool.submit(run_until_finished, spec) for _, spec in protected]
            for result in jobs:
                result.result()


def run_until_finished(spec):
    while not any((WORK / f"{spec['label']}.{e}").exists() for e in ("done", "failed")):
        ran = False
        for gpu in (0, 2, 1, 3):
            with (GROUPS / f"gpu-{gpu}.lock").open("a") as card:
                if not claim(card):
                    continue
                free = free_memory(gpu)
                if free < 18600:
                    continue
                if run_one(spec, gpu, min(20500, free - 1450), False):
                    ran = True
                    break
        if not ran:
            time.sleep(25)

if __name__ == "__main__":
    main()

