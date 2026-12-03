# LoRA Placement After Decoder-Block Pruning

Research code and experiment records for **Farouk Azhari’s COE 549 final paper, Lebanese American University**. The study compares Nearby and Spaced low-rank adapters after deleting original decoder blocks 21–24 from Qwen2.5-3B-Instruct. Both policies train eight rank-8 query/value adapter sites, for 409,600 trainable parameters per run, using the same pruned checkpoint and token budget.

| WikiText-2 negative log-likelihood (nats/token, lower is better) | Intact | Pruned | Nearby | Spaced |
|---|---:|---:|---:|---:|
| Held-out loss | 2.2054 | 2.4215 | 2.3381 | 2.3438 |

Recovery arms are means over seeds 11, 22, 33, 44 and 55. Nearby minus Spaced averaged −0.00574 nats/token (95% paired t interval [−0.00826, −0.00323]), inside the study’s 1% perplexity tolerance. Mean timed training was approximately 799 s for Nearby and 1,125 s for Spaced. Neither arm improved average HellaSwag or ARC-Easy accuracy above the pruned anchor. These estimates describe one model and pruning mask. Adapter depth and distance from the deletion vary together in this setup.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/setup/` | Data acquisition, pinned Linux wheel build and offline input verification |
| `notebooks/` | Main study pipeline, numbered 01 through 10 |
| `notebooks/exploratory/` | A4 all-layer exploration, outside the paper’s primary comparison |
| `scripts/` | CPU reproduction entry point and pinned model acquisition helper |
| `results/inputs/` | Frozen loss, per-article and per-question records, training logs, timing trials, protocols and upstream audit records. Also includes the Python scripts exported from the executed jobs. |
| `results/paper/` | Original notebook 10 tables, plots and analysis manifest |
| `results/manuscript_figures/` | Redesigned vector figures from the submission manuscript |

The archive contains code, structured experiment outputs and figures. Download the original model and datasets through their providers, and regenerate checkpoints and wheel bundles through the setup steps. The large model weights, raw data, adapter checkpoint binaries, wheels and notebook console logs are outside the archive.

## 1. Reproduce the paper’s primary results on CPU

Use Python 3.11 or 3.12. On Windows PowerShell, from the repository root:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-analysis.txt
.venv\Scripts\python.exe scripts/reproduce_results.py
```

On Linux or macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-analysis.txt
.venv/bin/python scripts/reproduce_results.py
```

Only the package installation needs network access. The script checks the input hashes from the original analysis manifest, runs notebook 10’s analysis cells, writes tables and eight plot pairs to `build/analysis/`, and checks key results against the archived tables. It regenerates the original notebook plots. The formatted manuscript plots are supplied separately as PDF files. Pinned versions reflect the original analysis environment. An optional `--output build/another-analysis` path keeps outputs from separate runs apart.

To regenerate the redesigned manuscript figures, run `python scripts/plot_manuscript_figures.py` with the same environment. To check the article-omission sensitivity and HellaSwag answer changes reported in the manuscript, run `python scripts/manuscript_checks.py`.

### Trace the reported results

- **Table I:** `results/paper/all_loss_scores.csv` contains all anchor and seed-level text losses. Report a single evaluation for each anchor and average NLL across the five seeds for each recovery arm. `downstream_summary.csv` stores accuracy as a fraction. Multiply by 100 to report percentages. Raw item correctness is in `results/inputs/08b_tasks/group_*/`.
- **Paired WikiText-2 plot (Fig. 6):** `paired_seed_results.csv` contains the five differences. `primary_result.csv` contains the paired t interval and tolerance. `article_bootstrap.csv` contains 2,000 joint resamples based on `results/inputs/08a_loss/wiki_articles.csv`.
- **Repair and efficiency:** See `repair_by_seed.csv`, `training_cost_summary.csv` and `latency_summary.csv`. Timed training measures synchronized optimizer updates. Inference latency uses the intact and pruned anchors and the merged Nearby model from seed 11. Its original workload and repetitions are recorded in `results/inputs/09_cost_latency/protocol.json`.
- **Provenance:** `analysis_manifest.json` records the notebook 10 input hashes. `results/inputs/provenance/` captures the pruning, placement, validation and pilot checks. Seed folders retain the original run summaries and training orders.

## 2. Rerun the model experiments on Kaggle

Use a Linux x86-64 Kaggle Python runtime with the same Python minor version for wheel preparation, verification and GPU jobs. The original training environment used a single NVIDIA T4, PyTorch 2.6.0 + CUDA 12.4, Transformers 4.51.3, PEFT 0.15.2, Accelerate 1.6.0, Datasets 3.6.0 and lm-eval 0.4.8. Allow several GB each for the model and wheel bundle, plus temporary room for the pruned model and run outputs.

### Prepare inputs

1. **00a — Model.** On an internet-enabled machine with Python 3.11 or later, install `huggingface_hub` with `python -m pip install huggingface_hub` and run `python scripts/download_model.py`. This replacement for the original acquisition notebook downloads the pinned model revision and builds `qwen3b_assets/asset_manifest.json`. Upload `qwen3b_assets` as a Kaggle input with `model/` beside the manifest, or reuse the original 00a saved output. The regenerated manifest records the new export. Do not mix new and old stages whose manifests reference different hashes.
2. **00b — Data.** Run `setup/00b_download_data.ipynb` on CPU with internet enabled. It fetches English C4 shards, WikiText-2 raw test, a deterministic HellaSwag validation sample and ARC-Easy test. It writes `sgpt_data_assets/data_manifest.json` plus a dataset revision lock. Use an original saved 00b output or supply the original `dataset_revisions.json` through `REUSE_REVISIONS` to match the original revisions exactly. The archive includes the published scores, but the original dataset revision lock is unavailable here. A fresh 00b run resolves and records current dataset revisions.
3. **00c — Runtime.** Run `setup/00c_build_wheels.ipynb` on CPU with internet enabled. Expect `PINNED IMPORTS VERIFIED`. Save the full `sgpt_training_wheels/` output.
4. **00d — Offline check.** Attach the completed 00a, 00b and 00c artifacts. Run `setup/00d_verify_offline.ipynb` on CPU with internet disabled. Expect `OFFLINE ASSETS VERIFIED`.

Import each notebook into its own Kaggle notebook, attach upstream **saved outputs** as inputs, and save and run all cells. For stages 01–10 use internet off. If a stage expects one manifest and finds multiple matches, remove duplicate input versions. Keep generated folder names intact.

### Run order

| Stage | Machine | Attach completed outputs | What to verify |
|---|---|---|---|
| 01 — feasibility | T4 | 00a, 00b, 00c | Inspect `feasibility.json` |
| 02 — fixed C4 splits | CPU | 00a, 00b, 00c | `split_manifest.json` and token arrays |
| 03 — block influence and pruning | T4 | 00a, 00c, 02 | `bi.csv`, `pruning_manifest.json` and pruned `model/`. Check the selected blocks against the archived mask. |
| 04 — surgery validation | T4 | 00a, 00c, 03 | `validation.json` passes |
| 05 — placement audit | CPU | 03, 04 | Record `placements.json` and verify the two equal budgets |
| 06 — pilot training | T4 | 00c, 02, 03, 05 | Save all four pilot jobs, including adapters |
| 06b — saved-adapter recheck | T4 | 00c, 02, 03, 05, 06 | Confirm the recheck and checkpoint diagnostics |
| 07 — final recovery | T4 | 00c, 02, 03, 05, 06b | Set `FINAL_SEED` to 11, 22, 33, 44 and 55 in separate runs. Leave both primary arms enabled. Save each intact `07_seedNN/` directory and verify both arms in its summary. |
| 08a — text loss | T4 | 00a, 00b, 00c, 02, 03, all five 07 outputs | `08a_loss/loss_summary.csv` and article-level records |
| 08b — choice tasks | T4 | 00a, 00b, 00c, 02, 03, matching 07 output for each nonzero group | Set `GROUP` to 0 for the anchors, then run once per recovery seed with its matching input |
| 09 — cost and latency | T4 | 00a, 00c, 03, all five 07 outputs | Training cost tables and repeated inference trials |
| 10 — aggregate results | CPU | 08a, all six 08b outputs, 09, 03, 05, 06b, all five 07 outputs | `10 STATS AND FIGURES PASSED` and eight plots. If analysis imports are missing, prepare the versions in `requirements-analysis.txt` or use the local CPU recipe. |

Use saved output versions throughout, particularly across paired training and evaluation. Rebuilding on a later Kaggle image, using different inputs or changing the accelerator can change measured quality or timing. Compare rebuilt runs with the archived manifests and treat machine timing as workload-specific.

## Upstream assets and attribution

- Model and upstream license: [Qwen2.5-3B-Instruct at the pinned revision](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1)
- Datasets: [C4](https://huggingface.co/datasets/allenai/c4), [WikiText](https://huggingface.co/datasets/Salesforce/wikitext), [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag), [ARC](https://huggingface.co/datasets/allenai/ai2_arc)
- Method references: [ShortGPT](https://aclanthology.org/2025.findings-acl.1035/) and [LoRA](https://arxiv.org/abs/2106.09685)

No separate license has been selected for this repository. Upstream assets retain their own terms.


## Publish to GitHub

Extract the ZIP and open the extracted folder containing this README. Commit the **contents** of that folder so the README is at the repository root. For an existing repository, copy the contents into its local clone, review `git status`, then commit and push through your existing remote. For a new repository, use GitHub Desktop or initialize Git in this folder and connect it to your remote. Keep generated model and experiment outputs outside the Git working tree.
