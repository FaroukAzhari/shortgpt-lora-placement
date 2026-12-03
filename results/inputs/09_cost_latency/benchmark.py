from pathlib import Path
import csv
import gc
import hashlib
import json
import platform
import subprocess
import time

import numpy as np
import peft
import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/kaggle/input")
OUT = Path(__file__).parent
ARMS = ("A2_nearby", "A3_spaced")
SEEDS = (11, 22, 33, 44, 55)

def one(pattern):
    found = list(ROOT.rglob(pattern))
    if len(found) != 1:
        raise ValueError(f"Expected one {pattern}, found {found}")
    return found[0]

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def save_csv(name, rows):
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def collect_costs(prune_hash, wheel_hash):
    rows = []
    selected = None
    for seed in SEEDS:
        summary = one(f"07_seed{seed}/run_summary.json")
        run = read(summary)
        assert run["passed"] and run["seed"] == seed
        assert len(run["results"]) == 2 and {r["arm"] for r in run["results"]} == set(ARMS)
        for r in run["results"]:
            assert r["seed"] == seed and r["passed"] and r["exact_reload"]
            assert r["model"] == prune_hash and r["wheel_manifest"] == wheel_hash
            assert r["steps"] == 256 and r["input_tokens"] == 1048576 and r["trainable_params"] == 409600
            adapter = summary.parent / r["arm"] / "adapter"
            weights = adapter / "adapter_model.safetensors"
            assert sha(weights) == r["adapter_sha256"] and weights.stat().st_size == r["adapter_weight_bytes"]
            if seed == 11 and r["arm"] == ARMS[0]:
                selected = adapter
            fields = ("arm", "seed", "steps", "lr", "input_tokens", "training_seconds", "tokens_per_second",
                      "peak_allocated_gib", "peak_reserved_gib", "trainable_params", "adapter_weight_bytes",
                      "overflow_retries", "adapter_sha256")
            rows.append({k:r[k] for k in fields})
    assert selected is not None and len(rows) == 10
    save_csv("training_costs.csv", rows)
    return selected

@torch.inference_mode()
def trial(model, prompt):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = model(prompt, use_cache=True)
    token = result.logits[:, -1].argmax(-1, keepdim=True)
    cache = result.past_key_values
    del result
    torch.cuda.synchronize()
    first = time.perf_counter()
    for _ in range(63):
        result = model(token, past_key_values=cache, use_cache=True)
        token = result.logits[:, -1].argmax(-1, keepdim=True)
        cache = result.past_key_values
        del result
    torch.cuda.synchronize()
    end = time.perf_counter()
    assert cache.get_seq_length() == 319
    return (first-start)*1000, (end-first)*1000

def main():
    assert torch.cuda.device_count() == 1 and "T4" in torch.cuda.get_device_name()
    asset, prune, wheels = map(one, ("asset_manifest.json", "pruning_manifest.json", "wheel_manifest.json"))
    intact = asset.parent / "model"
    short = prune.parent / "model"
    adapter = collect_costs(sha(prune), sha(wheels))
    metadata = read(prune)
    for name, info in read(asset)["files"].items():
        assert sha(intact / Path(name).name) == info["sha256"]
    for name, info in metadata["files"].items():
        assert sha(prune.parent / name) == info["sha256"]
    tokenizer = AutoTokenizer.from_pretrained(intact, local_files_only=True)
    text = "A research team measured the time required to process a prompt and generate a response. "
    ids = tokenizer(text * 40, add_special_tokens=False)["input_ids"][:256]
    assert len(ids) == 256
    prompt = torch.tensor([ids], device="cuda")
    labels = ("A0_intact", "A1_pruned", "A2_nearby_merged_seed11")
    protocol = dict(gpu=torch.cuda.get_device_name(), driver=subprocess.check_output(
        ["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).splitlines()[0],
        python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
        transformers=transformers.__version__, peft=peft.__version__, batch_size=1, prompt_ids=ids,
        prompt_tokens=256, new_tokens=64, cached_decode_steps=63, warmups=3, repetitions=10,
        attention="sdpa", precision="fp16", cache=True, order=labels,
        timing="Synchronized wall clock. Prefill includes greedy token 1. Decode emits tokens 2 through 64; EOS ignored.",
        asset_sha256=sha(asset), pruning_manifest_sha256=sha(prune), wheels_sha256=sha(wheels),
        adapter_sha256=sha(adapter/"adapter_model.safetensors"), script_sha256=sha(Path(__file__)),
        bi_seconds=metadata["bi_seconds"], selection_seconds=metadata["selection_seconds"])
    (OUT/"protocol.json").write_text(json.dumps(protocol, indent=2))
    raw, summary = [], []
    for label in labels:
        print("Loading", label, flush=True)
        model = AutoModelForCausalLM.from_pretrained(intact if label == labels[0] else short,
            local_files_only=True, torch_dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
        assert len(model.model.layers) == (36 if label == labels[0] else 32)
        if label == labels[2]:
            model = PeftModel.from_pretrained(model, adapter).eval().merge_and_unload(safe_merge=True).eval()
            assert not any("lora_" in name for name,_ in model.named_parameters())
        for _ in range(3):
            trial(model, prompt)
        torch.cuda.reset_peak_memory_stats()
        measured = []
        for rep in range(1,11):
            pre, dec = trial(model, prompt)
            measured.append((pre, dec))
            raw.append(dict(model=label, repetition=rep, prefill_ms=pre, decode63_ms=dec,
                       end_to_end_ms=pre+dec, prefill_input_tok_s=256000/pre, decode_tok_s=63000/dec))
        times = np.array(measured)
        assert np.isfinite(times).all() and (times>0).all()
        for phase, series, tokens in (("prefill", times[:,0], 256), ("cached_decode", times[:,1], 63),
                                      ("end_to_end", times.sum(axis=1), 64)):
            q1, med, q3 = np.percentile(series,[25,50,75])
            summary.append(dict(model=label, phase=phase, median_ms=med, p25_ms=q1, p75_ms=q3,
                median_tokens_per_second=np.median(tokens*1000/series),
                speedup_vs_intact=next((r["median_ms"]/med for r in summary if r["phase"]==phase), 1.0),
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
        save_csv("latency_trials.csv", raw)
        save_csv("latency_summary.csv", summary)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    assert len(raw)==30 and len(summary)==9
    print("09 COST AND LATENCY PASSED", flush=True)

if __name__ == "__main__":
    main()

