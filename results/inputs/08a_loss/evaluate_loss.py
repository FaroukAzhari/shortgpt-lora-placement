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
OUT = Path("/kaggle/working/08a_loss")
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

def windows(n):
    previous = 1
    for begin in range(0,n,256):
        end = min(n,begin+512)
        if previous < end:
            yield begin,end,previous
        previous = end
        if end == n:
            break

def paired_inputs():
    jobs = [("A0_intact",0,None),("A1_pruned",0,None)]
    for seed in SEEDS:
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
jobs=paired_inputs()
tokenizer=AutoTokenizer.from_pretrained(intact,local_files_only=True,use_fast=True)
rec=read(data)["sources"]["wikitext"]
wiki_path=data.parent/rec["path"]
assert digest(wiki_path)==rec["sha256"]
lines=pq.read_table(wiki_path,columns=["text"]).column(0).to_pylist()
text="\n\n".join(lines)
titles=[]
starts=[]
offset=0
for line in lines:
    title=line.strip()
    if re.fullmatch(r"=\s+[^=].*?\s+=",title) and not title.endswith("= ="):
        titles.append(title)
        starts.append(offset)
    offset+=len(line)+2
assert len(titles)>1 and not text[:starts[0]].strip()
enc=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
ids=torch.tensor(enc.input_ids)
article=np.array([max(0,bisect.bisect_right(starts,a)-1) for a,b in enc.offset_mapping])
assert len(article)==len(ids) and (np.diff(article)>=0).all()
rc=sm["splits"]["reserved"]
cpath=split.parent/rc["filename"]
assert digest(cpath)==rc["sha256"]
c4=torch.from_numpy(np.load(cpath,allow_pickle=False)).long()
assert c4.shape==(256,512)
base_id=dict(code=digest(Path(__file__)),asset=digest(asset),prune=digest(prune),data=digest(data),
             splits=digest(split),wheels=digest(one("wheel_manifest.json")),gpu=torch.cuda.get_device_name())
write(OUT/"protocol.json",dict(**base_id,context=512,stride=256,wiki_tokens=len(ids),articles=len(titles),
    text_join="two newlines between all raw rows; continuous context; no special tokens; skip first corpus token",
    c4_targets=256*511,adapter_mode="unmerged",model_dtype="float16"))

@torch.inference_mode()
def losses(model,row,first):
    x=row.unsqueeze(0).cuda()
    logits=model(x,use_cache=False).logits[0,first-1:-1].float()
    values=F.cross_entropy(logits,x[0,first:],reduction="none").double().cpu().numpy()
    assert np.isfinite(values).all()
    return values

def metric(total,count):
    nll=float(total/count)
    return dict(scored_tokens=int(count),nll_sum=float(total),nll=nll,ppl=math.exp(nll))

def score(arm,seed,adapter):
    label=f"{arm}_seed{seed}"
    filename=f"{label}.json"
    key=dict(**base_id,arm=arm,seed=seed,adapter=digest(adapter/"adapter_model.safetensors") if adapter else None,
             adapter_config=digest(adapter/"adapter_config.json") if adapter else None)
    for p in [OUT/filename,*INPUT.rglob(f"08a_loss/{filename}")]:
        if p.is_file():
            cached=read(p)
            if cached["identity"]==key:
                write(OUT/filename,cached)
                print("Reused",label,flush=True)
                return cached
    print("Scoring",label,flush=True)
    start=time.perf_counter()
    model=AutoModelForCausalLM.from_pretrained(intact if arm=="A0_intact" else short,
            torch_dtype=torch.float16,attn_implementation="sdpa",local_files_only=True).cuda()
    if adapter:
        model=PeftModel.from_pretrained(model,adapter)
    model.eval()
    sums=np.zeros(len(titles))
    counts=np.zeros(len(titles),dtype=int)
    for begin,end,first in windows(len(ids)):
        values=losses(model,ids[begin:end],first-begin)
        groups=article[first:end]
        np.add.at(sums,groups,values)
        np.add.at(counts,groups,1)
    assert np.array_equal(counts,np.bincount(article[1:],minlength=len(titles)))
    assert counts.sum()==len(ids)-1 and min(counts)>0
    articles=[dict(article=i,title=t,**metric(sums[i],counts[i])) for i,t in enumerate(titles)]
    csum=sum(losses(model,row,1).sum() for row in c4)
    report=dict(identity=key,arm=arm,seed=seed,wikitext=metric(sums.sum(),counts.sum()),
                reserved_c4=metric(csum,len(c4)*511),articles=articles,seconds=time.perf_counter()-start)
    write(OUT/filename,report)
    print(label,"WikiText NLL",report["wikitext"]["nll"],flush=True)
    return report

reports=[]
for job in jobs:
    reports.append(score(*job))
    gc.collect()
    torch.cuda.empty_cache()
table("loss_summary.csv",[dict(arm=r["arm"],seed=r["seed"],dataset=d,**r[d])
     for r in reports for d in ("wikitext","reserved_c4")])
table("wiki_articles.csv",[dict(arm=r["arm"],seed=r["seed"],**a) for r in reports for a in r["articles"]])
by_arm={(r["seed"],r["arm"]):r for r in reports}
table("paired_wiki.csv",[dict(seed=s,nearby=by_arm[s,ARMS[0]]["wikitext"]["nll"],
    spaced=by_arm[s,ARMS[1]]["wikitext"]["nll"],
    D=by_arm[s,ARMS[0]]["wikitext"]["nll"]-by_arm[s,ARMS[1]]["wikitext"]["nll"]) for s in SEEDS])
print("08A LOSS EVALUATION PASSED",flush=True)
