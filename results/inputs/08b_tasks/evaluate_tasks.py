from pathlib import Path
import bisect
import csv
import gc
import hashlib
import json
import math
import re
import time
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/08b_tasks")
OUT.mkdir(exist_ok=True)
SEEDS = (11,22,33,44,55)
ARMS = ("A2_nearby","A3_spaced")

def one(name):
    paths = list(INPUT.rglob(name))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one {name}, found {paths}")
    return paths[0]

def read(p):
    return json.loads(p.read_text())

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def write(p, obj):
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    temp.replace(p)

def table(name, rows):
    with (OUT/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def paired_inputs():
    jobs = [] if GROUP else [("A0_intact",0,None),("A1_pruned",0,None)]
    for seed in ([GROUP] if GROUP else []):
        p = one(f"07_seed{seed}/run_summary.json")
        s = read(p)
        assert s["passed"] and s["seed"]==seed and len(s["results"])==2
        assert {r["arm"] for r in s["results"]}==set(ARMS)
        for r in s["results"]:
            assert r["seed"]==seed and r["passed"] and r["exact_reload"]
            assert r["model"]==digest(prune) and r["splits"]==digest(split)
            assert r["order"]==digest(p.parent/"training_order.npy")
            assert r["lr"]==0.0003 and r["steps"]==256 and r["trainable_params"]==409600
            adapter=p.parent/r["arm"]/"adapter"
            assert digest(adapter/"adapter_model.safetensors")==r["adapter_sha256"]
            cfg=read(adapter/"adapter_config.json")
            assert sorted(cfg["layers_to_transform"])==sorted(r["compressed_indices"])
            assert cfg["r"]==8 and cfg["lora_alpha"]==16 and set(cfg["target_modules"])=={"q_proj","v_proj"}
            jobs.append((r["arm"],seed,adapter))
    return jobs

assert torch.cuda.device_count()==1 and "T4" in torch.cuda.get_device_name()
asset,data,split,prune = map(one,("asset_manifest.json","data_manifest.json","split_manifest.json","pruning_manifest.json"))
sm=read(split)
for p in (asset,data,one("wheel_manifest.json")):
    assert sm["inputs"][p.name]==digest(p)
assert read(prune)["split_manifest_sha256"]==digest(split)
intact=asset.parent/"model"
short=prune.parent/"model"
for name,info in read(asset)["files"].items():
    assert digest(intact/Path(name).name)==info["sha256"],name
for name,info in read(prune)["files"].items():
    assert digest(prune.parent/name)==info["sha256"],name
import sys
GROUP = int(sys.argv[1])
assert GROUP in (0,*SEEDS)
OUT = OUT / f"group_{GROUP}"
OUT.mkdir(exist_ok=True)
jobs=paired_inputs()

import lm_eval
from importlib.metadata import version
from lm_eval.api.task import ConfigurableTask
from lm_eval.models.huggingface import HFLM
from lm_eval.utils import load_yaml_config

assert version("lm_eval") == "0.4.8"
specs = [("hellaswag", "validation", "acc_norm", 1000),
         ("arc_easy", "test", "acc", 2376)]
task_root = Path(lm_eval.__file__).parent / "tasks"
summary = []
for arm, seed, adapter in jobs:
    backbone = intact if arm == "A0_intact" else short
    model = HFLM(pretrained=str(backbone), tokenizer=str(intact),
                 dtype="float16", device="cuda:0", batch_size=1,
                 peft=str(adapter) if adapter else None)
    for name, split_name, metric, count in specs:
        entry = read(data)["exports"][name]
        source = data.parent / entry["path"]
        assert digest(source) == entry["sha256"]
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        ids = [row["_source_row"] for row in rows]
        assert len(rows) == len(set(ids)) == count == entry["rows"]
        paths = list(task_root.rglob(name + ".yaml"))
        assert len(paths) == 1, paths
        cfg = load_yaml_config(yaml_path=str(paths[0]))
        cfg.update(dataset_path="json", dataset_name=None,
                   dataset_kwargs={"data_files": {split_name: str(source)}},
                   training_split=None, fewshot_split=None, num_fewshot=0,
                   validation_split=split_name if split_name=="validation" else None,
                   test_split=split_name if split_name=="test" else None)
        task = ConfigurableTask(config=cfg)
        print(arm, seed, name, count, flush=True)
        result = lm_eval.simple_evaluate(model=model, tasks=[task], num_fewshot=0,
                                         bootstrap_iters=0, log_samples=True,
                                         apply_chat_template=False)
        samples, = result["samples"].values()
        samples = sorted(samples, key=lambda item: item["doc_id"])
        assert [x["doc_id"] for x in samples] == list(range(count))
        processed = task.eval_docs
        items = []
        for row, x in zip(rows, samples):
            doc = x["doc"]
            if "_source_row" in doc:
                assert doc["_source_row"] == row["_source_row"]
            elif name == "hellaswag":
                assert processed[x["doc_id"]] == doc
            else:
                assert doc["id"] == row["id"]
            hit = x[metric]
            assert hit in (0, 1)
            items.append(dict(source_row=row["_source_row"], correct=int(hit)))
        score = sum(x["correct"] for x in items) / count
        metrics, = result["results"].values()
        assert abs(metrics[metric + ",none"] - score) < 1e-10
        record = dict(arm=arm, seed=seed, task=name, metric=metric, score=score,
                      n=count, data_sha256=entry["sha256"], yaml_sha256=digest(paths[0]),
                      weights_manifest=digest(asset if backbone==intact else prune),
                      adapter_sha256=digest(adapter/"adapter_model.safetensors") if adapter else None,
                      harness=version("lm_eval"), num_fewshot=0, chat_template=False)
        write(OUT/f"{arm}_{name}.json", dict(**record, items=items))
        summary.append(record)
        table("scores.csv", summary)
    del model, result, task
    gc.collect()
    torch.cuda.empty_cache()
assert len(summary) == 4
print("08b GROUP PASSED", GROUP, flush=True)
