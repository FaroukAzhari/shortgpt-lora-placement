"""Run the published analysis notebook's Python cells on the archived inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "results" / "paper"
INPUTS = ROOT / "results" / "inputs"

def check_inputs():
    manifest = json.loads((PAPER / "analysis_manifest.json").read_bytes())
    for pattern, expected in manifest["input_sha256"].items():
        matches = list(INPUTS.rglob(pattern))
        if len(matches) != 1:
            raise ValueError(f"Expected one archived input matching {pattern}: {matches}")
        payload = matches[0].read_bytes()
        hashes = {hashlib.sha256(x).hexdigest() for x in (payload, payload.replace(b"\r\n", b"\n"))}
        if expected not in hashes:
            raise ValueError(f"Input hash mismatch: {matches[0]}")
    return len(manifest["input_sha256"])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "analysis")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT or ROOT / "results" in [output, *output.parents] or output == Path.cwd():
        parser.error("Choose a separate output directory, such as build/analysis.")
    count = check_inputs()
    os.environ.update(SHORTGPT_INPUT=str(INPUTS), SHORTGPT_OUTPUT=str(output), MPLBACKEND="Agg")
    notebook = ROOT / "notebooks" / "10_stats_and_figures.ipynb"
    scope = {"__name__": "__main__"}
    for cell in json.loads(notebook.read_bytes())["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), str(notebook), "exec"), scope)
    for name in ("primary_result", "paired_seed_results", "article_bootstrap", "repair_by_seed",
                 "downstream_summary", "training_cost_summary", "latency_summary"):
        expected = pd.read_csv(PAPER / (name + ".csv"))
        actual = pd.read_csv(output / (name + ".csv"))
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, atol=1e-10, rtol=1e-8)
    np.testing.assert_equal(len(list(output.glob("fig_*.pdf"))), 8)
    print(f"Verified {count} archived inputs, seven result tables and eight generated plots.")
    print(f"Results: {output}")

if __name__ == "__main__":
    main()

