import csv
import gc
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM

import os
seed = int(os.environ["FINAL_SEED"])
out = Path(f"/kaggle/working/07_seed{seed}")
out.mkdir(exist_ok=True)
def find(name):
    paths = list(Path("/kaggle/input").rglob(name))
    assert len(paths)==1, (name, paths)
    return paths[0]
def read(p):
    return json.loads(p.read_text())
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,x):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False))
    tmp.replace(p)

mp,sp,ap=find("pruning_manifest.json"),find("split_manifest.json"),find("placements.json")
meta,splits,audit=map(read,(mp,sp,ap))
assert meta["saved"] and splits["passed"] and audit["passed"]
assert audit["checkpoint_manifest_sha256"]==sha(mp) and audit["mask_sha256"]==meta["mask_sha256"]
assert meta["split_manifest_sha256"]==sha(sp)
assert splits["inputs"]["wheel_manifest.json"]==sha(find("wheel_manifest.json"))
assert not audit["primary_identical"]
assert torch.cuda.device_count()==1 and "T4" in torch.cuda.get_device_name()
local=Path("/kaggle/temp/pilot_model")
local.mkdir(exist_ok=True)
for rel,info in meta["files"].items():
    dest=local/Path(rel).name
    if not dest.exists() or sha(dest)!=info["sha256"]:
        print("Staging",dest.name,flush=True)
        shutil.copyfile(mp.parent/rel,dest)
        assert sha(dest)==info["sha256"]
def array(name):
    rec=splits["splits"][name]
    p=sp.parent/rec["filename"]
    assert sha(p)==rec["sha256"]
    return torch.from_numpy(np.load(p,allow_pickle=False)).long()
train,dev=array("recovery"),array("dev")
assert train.shape==(8192,512) and dev.shape==(128,512)
order=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed))[:2048]
np.save(out/"training_order.npy",order.numpy())
def backbone():
    return AutoModelForCausalLM.from_pretrained(local,torch_dtype=torch.float16,
        local_files_only=True,attn_implementation="sdpa").cuda()
@torch.inference_mode()
def evaluate(m):
    m.eval()
    total=0.
    for row in dev:
        x=row[None].cuda()
        loss=m(x,labels=x,use_cache=False).loss
        total+=loss.float().item()*511
    value=total/(len(dev)*511)
    assert math.isfinite(value)
    return value
@torch.inference_mode()
def probe(m):
    m.eval()
    return m(dev[:1,:32].cuda(),use_cache=False).logits.detach().float().cpu()
def select(rows):
    scores=[]
    for lr in (1e-4,3e-4):
        for step in (64,256):
            vals=[r["dev_nll"] for r in rows if r["lr"]==lr and r["step"]==step]
            assert len(vals)==2
            scores.append(dict(lr=lr,step=step,mean_dev_nll=sum(vals)/2))
    low=min(x["mean_dev_nll"] for x in scores)
    winner=min((x for x in scores if x["mean_dev_nll"]<=low+0.001),key=lambda x:(x["step"],x["lr"]))
    return scores,winner

def pilot_decision():
    path = find("checkpoint_checks.json")
    diagnostic = read(path.parent / "pilot_diagnostic.json")
    assert diagnostic["checkpoint_manifest_sha256"] == sha(mp)
    assert diagnostic["split_manifest_sha256"] == sha(sp)
    assert diagnostic["placements_sha256"] == sha(ap)
    rows = read(path)
    arms = ("A2_nearby", "A3_spaced")
    expected = {(a,l,s) for a in arms for l in (0.0001,0.0003) for s in (64,256)}
    assert len(rows) == 8 and {(r["arm"],r["lr"],r["step"]) for r in rows} == expected
    assert all(r["exact_reload"] and r["seed"] == 7 and math.isfinite(r["dev_nll"]) for r in rows)
    failed = [r for r in rows if not r["fp16_merge_passed"]]
    assert [(r["arm"],r["lr"],r["step"]) for r in failed] == [("A3_spaced",0.0003,64)]
    scores, choice = select(rows)
    assert choice["lr"] == 0.0003 and choice["step"] == 256
    write(out/"pilot_decision.json", dict(chosen=choice,candidates=scores,
          diagnostic_sha256=sha(path.parent/"pilot_diagnostic.json"), checks_sha256=sha(path),
          exception="Spaced seed 7 at 3e-4 step 64 exceeded FP16 maximum error; both selected checkpoints passed."))
    return choice, diagnostic["pruned_dev_nll"]

def resume_state(directory, identity):
    candidates = [directory/"resume.pt", *Path("/kaggle/input").rglob(f"{out.name}/{directory.name}/resume.pt")]
    best = None
    for path in candidates:
        if path.is_file():
            candidate = torch.load(path, weights_only=True, map_location="cpu")
            if candidate["identity"] != identity:
                raise RuntimeError(f"Incompatible resume checkpoint at {path}")
            if best is None or candidate["step"] > best["step"]:
                best = candidate
    return best

def run_arm(arm, choice, baseline):
    name = arm["arm"]
    directory = out/name
    directory.mkdir(exist_ok=True)
    rank = arm["rank"]
    indices = arm["compressed_indices"]
    lr, steps = choice["lr"], choice["step"]
    identity = dict(seed=seed, arm=name, lr=lr, steps=steps, model=sha(mp), placements=sha(ap),
                    order=sha(out/"training_order.npy"), code=sha(Path(__file__)), splits=sha(sp),
                    wheel_manifest=sha(find("wheel_manifest.json")))
    state = resume_state(directory, identity)
    torch.manual_seed(seed)
    model = get_peft_model(backbone(), LoraConfig(task_type="CAUSAL_LM",r=rank,lora_alpha=2*rank,
        lora_dropout=0, bias="none", target_modules=["q_proj","v_proj"], layers_pattern="layers",
        layers_to_transform=indices))
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    params = {n:p for n,p in model.named_parameters() if p.requires_grad}
    expected = {f"base_model.model.model.layers.{i}.self_attn.{t}.lora_{ab}.default.weight"
                for i in indices for t in ("q_proj","v_proj") for ab in ("A","B")}
    assert set(params)==expected and all(p.dtype==torch.float32 for p in params.values())
    assert sum(p.numel() for p in params.values())==409600
    print(name, "409600 trainable parameters", *params, sep="\n", flush=True)
    initial = {n:p.detach().clone() for n,p in params.items()}
    frozen = [(p,p._version) for p in model.parameters() if not p.requires_grad]
    opt = torch.optim.AdamW(params.values(), lr=lr, betas=(0.9,0.999), weight_decay=0.)
    scaler = torch.amp.GradScaler("cuda",init_scale=1024)
    history, retries, allocated, reserved = [],0,0.,0.
    if state:
        with torch.no_grad():
            for n,p in params.items():
                p.copy_(state["params"][n])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        history,retries,allocated,reserved = (state[k] for k in ("history","retries","allocated","reserved"))
        assert len(history)==state["step"]
        print("Continuing",name,"after update",len(history),flush=True)
    torch.cuda.reset_peak_memory_stats()
    for step in range(len(history)+1, steps+1):
        model.train()
        rate=lr*min(step/5,1)
        opt.param_groups[0]["lr"]=rate
        torch.cuda.synchronize()
        start=time.perf_counter()
        for attempt in range(8):
            opt.zero_grad(set_to_none=True)
            losses=[]
            for row in train[order[(step-1)*8:step*8]]:
                x=row[None].cuda()
                with torch.autocast("cuda",dtype=torch.float16):
                    loss=model(x,labels=x,use_cache=False).loss
                losses.append(loss.detach())
                scaler.scale(loss/8).backward()
            value=torch.stack(losses).mean().item()
            assert math.isfinite(value)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params.values(),1.)
            before=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale()>=before:
                break
            retries+=1
        else:
            raise RuntimeError("Repeated FP16 overflow")
        torch.cuda.synchronize()
        history.append(dict(step=step,train_nll=value,seconds=time.perf_counter()-start,lr=rate))
        if step%32==0:
            allocated=max(allocated,torch.cuda.max_memory_allocated()/2**30)
            reserved=max(reserved,torch.cuda.max_memory_reserved()/2**30)
            checkpoint=dict(identity=identity,step=step,params={n:p.detach().cpu() for n,p in params.items()},
                optimizer=opt.state_dict(),scaler=scaler.state_dict(),cpu_rng=torch.get_rng_state(),
                gpu_rng=torch.cuda.get_rng_state(),history=history,retries=retries,allocated=allocated,reserved=reserved)
            torch.save(checkpoint,directory/"resume.tmp")
            (directory/"resume.tmp").replace(directory/"resume.pt")
            print(name,step,"/",steps,"training loss",value,flush=True)
    assert all(p._version==v and p.grad is None for p,v in frozen)
    assert all(torch.isfinite(p).all() and not torch.equal(p,initial[n]) for n,p in params.items())
    with (directory/"training.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    adapter=directory/"adapter"
    model.save_pretrained(adapter,save_embedding_layers=False)
    ref=probe(model)
    torch.save(ref,directory/"probe.pt")
    nll=evaluate(model)
    elapsed=sum(x["seconds"] for x in history)
    weights=adapter/"adapter_model.safetensors"
    result=dict(**identity,compressed_indices=indices,rank=rank,alpha=2*rank,trainable_params=409600,
        dev_nll=nll,dev_gain_vs_pruned=baseline-nll,input_tokens=steps*4096,training_seconds=elapsed,
        tokens_per_second=steps*4096/elapsed,peak_allocated_gib=allocated,peak_reserved_gib=reserved,
        overflow_retries=retries,adapter_weight_bytes=weights.stat().st_size,adapter_sha256=sha(weights),
        gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__),passed=False)
    write(directory/"result.json",result)
    del model,params,initial,frozen,opt
    gc.collect()
    torch.cuda.empty_cache()
    loaded=PeftModel.from_pretrained(backbone(),adapter)
    actual=probe(loaded)
    merged=probe(loaded.merge_and_unload(safe_merge=True))
    delta=(merged-ref).abs()
    mx=delta.max().item()
    rms=delta.square().mean().sqrt().item()
    exact=torch.equal(actual,ref)
    result.update(exact_reload=exact,merged_max_abs_logit_error=mx,merged_rms_logit_error=rms,
                  passed=exact and mx<=0.25 and rms<=0.03)
    write(directory/"result.json",result)
    print(name,"validation",result["passed"],"maximum",mx,"RMS",rms,flush=True)
    return result

choice,baseline=pilot_decision()
names=os.environ["FINAL_ARMS"].split(",")
results=[]
for name in names:
    arm=next(a for a in audit["arms"] if a["arm"]==name)
    results.append(run_arm(arm,choice,baseline))
    gc.collect()
    torch.cuda.empty_cache()
passed=all(r["passed"] for r in results)
write(out/"run_summary.json",dict(seed=seed,passed=passed,results=results))
print("07 VALIDATION PASSED" if passed else "07 VALIDATION NEEDS REVIEW",flush=True)
