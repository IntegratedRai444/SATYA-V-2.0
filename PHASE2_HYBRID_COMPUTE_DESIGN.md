# Phase 2 — Hybrid Remote-Compute Architecture Design

Satya AI deepfake detection platform — hybrid local/remote training infrastructure.
Status: DESIGN (Phase 2 of 7). No remote jobs dispatched, no credentials stored.

## 1. Current state (from Phase 1 discovery)

- **Local machine**: Windows 11, Python 3.14, torch 2.15.0+cpu, **CUDA unavailable** (CPU only).
  - Cannot do heavy training locally without unacceptable RAM/GPU load.
- **Models to train**: Xception (image, CPU-friendly), temporal_3dcnn + temporal_lstm (video).
  - R3D `model_trained.pth` already trained — do NOT overwrite.
- **Datasets on disk**: Kaggle (140k train images), eval_tmp videos (~300 + advff ~3.7k).
- **Python service**: FastAPI on port 8000, lazy model loading, DetectorSingleton (max 2 concurrent).
- **Auto-enable rule**: A detector loads only when its checkpoint is trained (BN running_var != 1.0).
  - `model_trained.pth` artifacts auto-enable Xception (image) and temporal models (video) — no env var strictly required.

## 2. Design goals

| Goal | How |
|---|---|
| Avoid local heavy training | Dispatch training to remote compute; local = dev, edit, integrate, smoke-test |
| Reproducible | Same training script runs local (CPU subset) and remote (full) |
| Recoverable | Periodic checkpoints, resumable runs, artifact verification |
| No secrets in Git | Auth via env vars / user-provided tokens at runtime |
| Preserve existing models | New `model_trained.pth` only replaces after validation |
| Unified interface | One CLI entrypoint for local + remote targets |

## 3. Remote compute targets evaluated

| Target | Free tier GPU | RAM | Max runtime | Storage | Best for |
|---|---|---|---|---|---|
| Google Colab | T4 (16GB VRAM) | ~12GB | ~12 hrs | /mnt/content (ephemeral) | Xception + temporal training |
| Kaggle Notebooks | P100/T4 (16GB VRAM) | ~30GB | ~9 hrs | /kaggle/working (ephemeral) | Xception on Kaggle dataset (native) |
| Local | None (CPU) | System RAM | Unlimited | models/ | Smoke tests, CPU subsets, integration |

**Recommendation**: Start with **Google Colab** (longer runtime, T4 GPU, easy file upload/download via Drive). **Kaggle Notebooks** as alternative (native access to the Kaggle dataset already on disk). Local CPU only for verification/subset runs.

> Neither Colab nor Kaggle is currently authenticated in this session. Per the operating rules, I will not bypass auth or assume account access. The user must provide OAuth/token participation when we move to Phase 3 (dispatch).

## 4. Unified execution interface

A single Python module `server/python/remote_train.py` with subcommands:

```
python remote_train.py init --target colab        # check env, write remote notebook
python remote_train.py prep --dataset kaggle      # stage dataset refs, verify integrity
python remote_train.py dispatch --arch xception   # submit training job to remote
python remote_train.py monitor --job <id>         # poll status, stream logs
python remote_train.py retrieve --job <id>        # download model_trained.pth + logs
python remote_train.py eval --arch xception       # run smoke_all.py + compare vs baseline
python remote_train.py integrate --arch xception  # copy artifact into models/, verify auto-enable
```

Each subcommand is non-interactive and reproducible. `dispatch` writes a self-contained notebook/script to the remote target; `monitor` polls via the target's API; `retrieve` downloads artifacts.

## 5. Training pipeline (per component)

1. **Identify component** (xception / temporal-3dcnn / temporal-lstm)
2. **Inspect training config** (`train_xception.py` args, `train_temporal.py` --arch)
3. **Validate dataset** (file counts, splits, checksums)
4. **Validate deps + hardware** (torch, torchvision, opencv; GPU presence)
5. **Select remote target** (Colab default, Kaggle fallback)
6. **Prepare environment** (pip install requirements, upload script)
7. **Dispatch job** (remote execution, non-interactive)
8. **Capture logs + metrics** (stream to local, save to `datasets/eval_tmp/`)
9. **Save checkpoints** (periodic, to remote working dir; `model_trained.pth` on best val)
10. **Detect failures** (non-zero exit, NaN loss, OOM → alert)
11. **Recover / resume** (checkpoint restart on failure)
12. **Evaluate** (accuracy vs baseline, load test, inference compatibility)
13. **Retrieve artifact** (`model_trained.pth` → `models/<arch>/model_trained.pth`)
14. **Validate integration** (load_xception() / temporal_probs() return trained status)
15. **Register model version** (update model_config.yaml, log in `datasets/eval_tmp/`)

**One job at a time** unless resources justify parallelism (avoid two GPU jobs simultaneously on the same account).

## 6. Resource management

| Resource | Local (CPU) | Remote (Colab/Kaggle) |
|---|---|---|
| RAM | Guard: stop if >80% system | Guard: stop if >80% |
| GPU | N/A (CPU only) | T4/P100 16GB VRAM; batch size tuned |
| Disk | models/, datasets/ | Remote /content or /kaggle/working (ephemeral — must retrieve) |
| DataLoader workers | 0 (Windows) | 2–4 |
| Temp files | datasets/eval_tmp/ | remote /tmp, cleaned after retrieve |

- Never pool memory across machines.
- Never delete original datasets or existing checkpoints.
- `STRICT_DEEPFAKE_MODE=true` — no fallback to untrained weights.

## 7. Checkpoint & artifact management

- **Checkpoint cadence**: every epoch, save `best-by-val-acc` only (avoid disk bloat).
- **Artifact naming**: `models/<arch>/model_trained.pth` (production), `models/<arch>/model_trained_v2.pth` (candidate, validated before promotion).
- **Logs**: `datasets/eval_tmp/<arch>_train_results.json` + remote stdout capture.
- **Experiment config**: `datasets/eval_tmp/<arch>_train_config.json` (args, seed, dataset counts, timestamp).
- **Resumption**: On re-dispatch, script checks for existing checkpoint and resumes from best.

## 8. Evaluation & integration gates (before a model is considered trained)

| Gate | Pass criteria |
|---|---|
| Load test | `load_xception()` / `temporal_probs()` returns trained status (BN running_var != 1.0) |
| Inference | Forward/backward on sample batch, output shape correct |
| Accuracy | val_acc >= baseline (R3D: 0.984; Xception/TBD on Kaggle val) |
| Latency | CPU inference < 2s per image (Xception), < 5s per clip (temporal) |
| No regression | Existing V4/ConvNeXt ensemble results unchanged on shared samples |

Only after all gates pass: copy artifact into `models/`, update `model_config.yaml`, commit.

## 9. Files to create (Phase 3 implementation)

```
server/python/remote_train.py        # unified CLI: init/prep/dispatch/monitor/retrieve/eval/integrate
server/python/remote_colab.ipynb     # Colab notebook template (Xception + temporal)
server/python/remote_kaggle.json     # Kaggle notebook metadata
server/python/remote_config.yaml     # targets, batch sizes, epochs per arch
```

No credentials, tokens, or API keys are committed. Auth happens via user-provided env vars at runtime.

## 10. Next step (Phase 3)

User approval needed to:
1. Create the `remote_train.py` infrastructure files.
2. Provide Colab/Kaggle authentication when dispatching (OAuth flow — user must participate).

No remote job will be dispatched without explicit go-ahead.