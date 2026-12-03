"""Recompute the manuscript's article and HellaSwag descriptive checks."""
from collections import Counter
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results" / "inputs"
SEEDS = (11, 22, 33, 44, 55)

def correctness(path):
    items = json.loads(path.read_bytes())["items"]
    return {item["source_row"]: item["correct"] for item in items}

def main():
    articles = pd.read_csv(ROOT / "08a_loss/wiki_articles.csv")
    totals = articles.groupby(["article", "arm"]).nll_sum.mean().unstack()
    tokens = articles.groupby("article").scored_tokens.first()
    diff = totals["A2_nearby"] - totals["A3_spaced"]
    loo = (diff.sum() - diff) / (tokens.sum() - tokens)
    print(f"Articles favoring Nearby: {(diff < 0).sum()}/{len(diff)}")
    print(f"Leave-one-article-out range: [{loo.min():.8f}, {loo.max():.8f}] nats/token")

    task_root = ROOT / "08b_tasks"
    baseline = correctness(task_root / "group_0/A1_pruned_hellaswag.json")
    for arm in ("A2_nearby", "A3_spaced"):
        counts = Counter()
        for seed in SEEDS:
            current = correctness(task_root / f"group_{seed}/{arm}_hellaswag.json")
            assert current.keys() == baseline.keys()
            counts.update(current[key] - baseline[key] for key in baseline)
        print(f"{arm}: {counts[1] / len(SEEDS):.1f} gained, {counts[-1] / len(SEEDS):.1f} lost")

if __name__ == "__main__":
    main()

