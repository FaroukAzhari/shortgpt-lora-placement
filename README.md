# Nearby Versus Evenly Spaced LoRA After Decoder-Block Pruning in Qwen2.5-3B-Instruct

**Farouk Azhari · COE 549 Advanced Large Language Models · Lebanese American University**

This repository accompanies the COE 549 final paper. It contains the experiment notebooks, archived evaluation records, and scripts for reproducing the paper’s analysis.

## Research question

After decoder blocks are removed, how do nearby and evenly spaced low-rank adaptation (LoRA) placements compare in held-out prediction quality and training time when they have the same budget?

We used ShortGPT’s Block Influence criterion to select four blocks for removal from Qwen2.5-3B-Instruct. Removing original blocks 21–24 (zero-based) reduced the decoder from 36 to 32 blocks. **Nearby** placed adapters in eight surviving blocks closest to the deletion. **Spaced** used eight sites distributed evenly across the shortened decoder. Both policies applied rank-8 LoRA to the attention query and value projections, with 409,600 trainable parameters and 1,048,576 input tokens per run.

## Main results

| Metric | Intact | Pruned | Nearby | Spaced |
|---|---:|---:|---:|---:|
| WikiText-2 NLL (nats/token, ↓) | 2.2054 | 2.4215 | 2.3381 | 2.3438 |
| Reserved C4 NLL (nats/token, ↓) | 2.6923 | 2.8677 | 2.8098 | 2.8132 |
| HellaSwag accuracy (%, ↑) | 71.80 | 64.60 | 64.46 | 63.34 |
| ARC-Easy accuracy (%, ↑) | 77.02 | 74.58 | 73.81 | 73.91 |
| Mean timed training (s, ↓) | — | — | 799.0 | 1,125.1 |

Negative log-likelihood (NLL) measures how well the model predicts the observed next token. The intact and pruned checkpoints are fixed baselines. Nearby and Spaced scores are means across paired seeds 11, 22, 33, 44, and 55.

- Nearby and Spaced recovered **38.6%** and **35.9%** of the WikiText-2 loss increase caused by pruning. The mean paired difference (Nearby minus Spaced) was **−0.00574 nats/token**, with a 95% paired t interval of **[−0.00826, −0.00323]**. The full interval fell within the study’s **1% perplexity equivalence margin**.
- Nearby used **29.0% less timed training** on the tested NVIDIA T4 setup. This measurement covers synchronized training updates.
- Both placements finished below the pruned baseline in mean HellaSwag and ARC-Easy accuracy. The comparison covers one model and one pruning mask. The two policies vary in both adapter depth and distance from the deletion.

## Reproduce the results on CPU

Clone the repository and enter its root directory. Use Python 3.11 or 3.12. The commands below use Python 3.12.

```bash
git clone https://github.com/FaroukAzhari/shortgpt-lora-placement.git
cd shortgpt-lora-placement
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-analysis.txt
.\.venv\Scripts\python.exe scripts/reproduce_results.py
```

**Linux or macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-analysis.txt
.venv/bin/python scripts/reproduce_results.py
```

The script checks the hashes of 45 archived inputs, reruns the analysis, compares seven output tables with the archived tables, and generates eight plots. Find the outputs in `build/analysis/`. Once the dependencies are installed, the analysis runs offline on CPU using the committed experiment records.

For the camera-ready plot layouts, run `scripts/plot_manuscript_figures.py` with the same virtual environment’s Python. It writes to `build/manuscript_figures/`. Run `scripts/manuscript_checks.py` to reproduce the WikiText-2 article-omission sensitivity check and the HellaSwag answer-change counts.

## Find the evidence

| What to inspect | Repository location |
|---|---|
| Paper Table I | [Text losses](results/paper/all_loss_scores.csv) and [downstream accuracy](results/paper/downstream_summary.csv) |
| Paired WikiText-2 results | [Seed-level differences](results/paper/paired_seed_results.csv), [confidence interval and margin](results/paper/primary_result.csv), and [article bootstrap](results/paper/article_bootstrap.csv) |
| Quality recovery and compute | [Recovery by seed](results/paper/repair_by_seed.csv), [training cost](results/paper/training_cost_summary.csv), and [inference latency](results/paper/latency_summary.csv) |
| Pruning and adapter placement | [Block Influence scores](results/inputs/provenance/bi.csv), [pruning mask](results/inputs/provenance/mask.json), and [adapter locations](results/inputs/provenance/placements.json) |
| Source records and input hashes | [Experiment records](results/inputs/) and [analysis manifest](results/paper/analysis_manifest.json) |
| Figures | [Manuscript PDFs](results/manuscript_figures/) and [original analysis plots](results/paper/) |

Downstream accuracy is stored as a fraction in the CSV files. Multiply by 100 to obtain the percentages shown in the paper. The latency study evaluated the intact and pruned checkpoints and the merged Nearby model from seed 11. The workload and repetitions are in the [latency protocol](results/inputs/09_cost_latency/protocol.json).

## Rerun the model experiments on Kaggle

The original GPU runs used a single NVIDIA T4 with PyTorch 2.6.0 and CUDA 12.4, Transformers 4.51.3, PEFT 0.15.2, Accelerate 1.6.0, Datasets 3.6.0, and lm-eval 0.4.8. Use the same Linux x86-64 Python minor version when building the wheels and running the notebooks.

1. **00a, model.** On an internet-enabled machine, install `huggingface_hub` with `python -m pip install huggingface_hub`, then run `python scripts/download_model.py`. Supply the resulting `qwen3b_assets/` directory as a Kaggle input, or use the original saved 00a output.
2. **00b, data.** Run [00b_download_data.ipynb](notebooks/setup/00b_download_data.ipynb) on CPU with internet enabled. It prepares English C4 shards, the WikiText-2 raw test split, a deterministic HellaSwag validation sample, and the ARC-Easy test split. To use the original dataset revisions, attach the original saved 00b output or supply the original `dataset_revisions.json` through `REUSE_REVISIONS`. A fresh run resolves and records current revisions. The original revision lock is required for an exact dataset rebuild and is absent from this repository.
3. **00c, dependencies.** Run [00c_build_wheels.ipynb](notebooks/setup/00c_build_wheels.ipynb) on CPU with internet enabled. Save the full `sgpt_training_wheels/` output after `PINNED IMPORTS VERIFIED`.
4. **00d, offline verification.** Attach the 00a, 00b, and 00c outputs to [00d_verify_offline.ipynb](notebooks/setup/00d_verify_offline.ipynb). Run on CPU with internet disabled and check for `OFFLINE ASSETS VERIFIED`.

Import each numbered notebook as a separate Kaggle job. For stages 01–10, disable internet and attach the listed stages’ saved outputs as inputs. Keep generated directory names intact and use consistent input versions across stages.

| Stage | Runtime | Attach saved outputs | Run or verify |
|---|---|---|---|
| 01 · Feasibility | T4 | 00a, 00b, 00c | Check `feasibility.json`. |
| 02 · C4 splits | CPU | 00a, 00b, 00c | Save the token arrays and `split_manifest.json`. |
| 03 · Block Influence and pruning | T4 | 00a, 00c, 02 | Save the scores, mask, manifest, and pruned model. |
| 04 · Pruning validation | T4 | 00a, 00c, 03 | Check that `validation.json` reports a pass. |
| 05 · Placement audit | CPU | 03, 04 | Check `placements.json` and the equal parameter budgets. |
| 06 · Pilot training | T4 | 00c, 02, 03, 05 | Save all four pilot runs and their adapters. |
| 06b · Pilot adapter recheck | T4 | 00c, 02, 03, 05, 06 | Save the rechecked results and checkpoint diagnostics. |
| 07 · Final training | T4 | 00c, 02, 03, 05, 06b | Run both placements for each `FINAL_SEED` (11, 22, 33, 44, 55). Save each complete `07_seedNN/` directory and check that both arms passed. |
| 08a · Held-out text loss | T4 | 00a, 00b, 00c, 02, 03, all five 07 outputs | Save the loss summary and article-level records. |
| 08b · Multiple-choice evaluation | T4 | 00a, 00b, 00c, 02, 03, matching 07 output for each recovery run | Run `GROUP = 0` for the two baselines, then run one group per recovery seed. |
| 09 · Training cost and inference latency | T4 | 00a, 00c, 03, all five 07 outputs | Save training costs and repeated latency measurements. |
| 10 · Aggregate results | CPU | 08a, all six 08b outputs, 09, 03, 05, 06b, all five 07 outputs | Check for `10 STATS AND FIGURES PASSED`. The local CPU procedure above uses the same analysis with the archived inputs. |

The repository includes the notebooks, analysis records, and manuscript figures. Acquire model weights and raw data through their upstream providers, and generate wheels and adapter checkpoints through the corresponding stages. A newer Kaggle image, different dataset revisions, or a different accelerator can change the results or timing.

## Upstream sources

- Model and upstream license — [Qwen2.5-3B-Instruct at the pinned revision](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1)
- Datasets — [C4](https://huggingface.co/datasets/allenai/c4), [WikiText](https://huggingface.co/datasets/Salesforce/wikitext), [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag), and [ARC](https://huggingface.co/datasets/allenai/ai2_arc)
- Methods — [ShortGPT](https://aclanthology.org/2025.findings-acl.1035/) and [LoRA](https://arxiv.org/abs/2106.09685)

Upstream assets retain their original terms. This repository currently has no separate license.
