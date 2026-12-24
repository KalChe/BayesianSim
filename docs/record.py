"""Records the runs shown on the demo page. From the repo root: python docs/record.py

It calls the functions in MultiFidelityBO.py unchanged, with the same settings
as its main block, and logs every evaluation. The one difference is that each
of the 50 trials gets its own random pool, so no method wins on a lucky pool.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import MultiFidelityBO as bo

DIM, POOL, TRIALS, BUDGET, M = 128, 1000, 50, 100, 100
COSTS = np.linspace(1, 5, M)
NOISES = np.linspace(0.2, 0.05, M)


class Logged(bo.Approximation):
    log = []

    def evaluate(self, x, j):
        y = super().evaluate(x, j)
        # GreedySeq scores several points per step and keeps the highest one.
        i = int(np.argmax(y))
        Logged.log.append([int(j), round(float(bo.true_g(x[i:i + 1])[0]), 3)])
        return y


def record(job):
    method, trial = job
    np.random.seed(trial)
    pool = bo.sample_on_sphere(DIM, POOL)
    apps = [Logged(c, n) for c, n in zip(COSTS, NOISES)]
    Logged.log = []
    # The repo loops over trials inside each method; run only this one.
    bo.tqdm = lambda it, desc="", **kw: [trial] if "trials" in desc else it
    run = {"GP": bo.multi_shot_gp, "Thompson": bo.multi_shot_thompson, "GreedySeq": bo.greedy_sequence}[method]
    run(apps, pool, [BUDGET], TRIALS)
    # Each look is [evaluator number, true height of the chosen point].
    return {"method": method, "trial": trial, "top": round(float(bo.true_g(pool).max()), 3), "looks": Logged.log}


if __name__ == "__main__":
    jobs = [(m, t) for t in range(TRIALS) for m in ("GP", "Thompson", "GreedySeq")]
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) // 2))) as pool:
        runs = list(pool.map(record, jobs))
    out = ROOT / "docs" / "runs.js"
    out.write_text("// Made by record.py\nconst RUNS = " + json.dumps(runs, separators=(",", ":")) + ";\n")
    print("wrote", out)
