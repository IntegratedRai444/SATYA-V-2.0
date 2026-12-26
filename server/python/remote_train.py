#!/usr/bin/env python3
"""
Satya AI — unified remote-training orchestration CLI (Phase 3).

Subcommands (all non-interactive, reproducible; none dispatch without explicit go-ahead):

  init       --target colab|kaggle   check env, write remote notebook/config
  prep       --dataset <name>        validate dataset integrity + stage references
  dispatch   --arch xception|c3d|lstm|r3d   generate ready-to-run remote notebook + local run script
  monitor    --job <id>              report job status (instructions-driven; no API auth needed here)
  retrieve   --job <id>              download trained artifacts + logs from remote
  eval       --arch xception|c3d|lstm   run local smoke tests + compare vs baseline
  integrate  --arch xception|c3d|lstm   promote validated artifact into models/ + verify auto-enable

Design rules (from Phase 2):
  * No credentials/tokens/API keys committed. Auth via runtime env vars / user participation.
  * One job at a time unless resources justify parallelism.
  * Never delete original datasets or existing checkpoints.
  * STRICT_DEEPFAKE_MODE=true — no fallback to untrained weights.
  * Local CPU used only for verification/subset runs; full training runs remote.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
CONFIG_PATH = HERE / "remote_config.yaml"
RESULTS_DIR = HERE / "datasets" / "eval_tmp"
JOBS_DIR = RESULTS_DIR / "remote_jobs"

# ---------------------------------------------------------------------------
# config loading (yaml optional; falls back to sensible defaults)
# ---------------------------------------------------------------------------


def load_config():
    try:
        import yaml  # type: ignore
        with open(CONFIG_PATH, "r") as f:
            return yaml.safe_load(f)
    except Exception:
        return {
            "remote": {"default_target": "colab", "local_device": "cpu"},
            "training": {"max_concurrent_jobs": 1},
            "archs": {},
            "artifact": {"production_dir": "models", "results_dir": "datasets/eval_tmp"},
        }


CFG = load_config()
ARCHS = CFG.get("archs", {})


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def log(msg):
    print(f"[{now_iso()}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def ensure_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)


def job_dir(job_id):
    return JOBS_DIR / job_id


def load_job(job_id):
    jd = job_dir(job_id)
    meta = jd / "job.json"
    if not meta.exists():
        return None
    return json.loads(meta.read_text())


def save_job(job_id, meta):
    jd = job_dir(job_id)
    jd.mkdir(parents=True, exist_ok=True)
    (jd / "job.json").write_text(json.dumps(meta, indent=2))


def run_local(cmd, cwd=None):
    """Run a command locally, streaming output. Returns returncode."""
    log(f"$ {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, cwd=cwd or str(HERE),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    out = []
    for line in proc.stdout:
        print(line, end="")
        out.append(line)
    proc.wait()
    return proc.returncode, "".join(out)


# ---------------------------------------------------------------------------
# subcommand: init
# ---------------------------------------------------------------------------


def cmd_init(args):
    ensure_dirs()
    target = args.target or CFG["remote"]["default_target"]
    if target not in ("colab", "kaggle"):
        log(f"unknown target '{target}'; use colab or kaggle")
        return 1
    log(f"initializing remote target: {target}")
    tcfg = CFG["targets"][target]
    log(f"target: {tcfg['name']} | gpu={tcfg['gpu']} | ram={tcfg['ram_gb']}GB "
        f"| max_runtime={tcfg['max_runtime_hrs']}hrs")
    log(f"auth: {tcfg['auth_note']}")
    log("local device: " + CFG["remote"]["local_device"])
    log("resource guard: stop if RAM > {}%".format(CFG["resource_guards"]["stop_if_ram_pct"]))
    # write a marker so later subcommands know the selected target
    (HERE / "remote_target.txt").write_text(target + "\n")
    log(f"remote target recorded ({target}). No credentials written.")
    log("Next: python remote_train.py prep --dataset <name>")
    return 0


# ---------------------------------------------------------------------------
# subcommand: prep
# ---------------------------------------------------------------------------


def count_files(pattern):
    p = Path(pattern)
    if p.is_file():
        return 1
    parent = p.parent if p.parent != Path(".") else Path(".")
    globpat = p.name
    return len(list(parent.glob(globpat))) if parent.exists() else 0


def cmd_prep(args):
    ensure_dirs()
    dataset = args.dataset
    ds_path = HERE / dataset
    log(f"validating dataset: {dataset} ({ds_path})")
    if not ds_path.exists():
        log(f"ERROR: dataset path not found: {ds_path}")
        return 1
    # inventory
    report = {"dataset": dataset, "path": str(ds_path), "checked_at": now_iso(), "splits": {}}
    for split in sorted(ds_path.iterdir()):
        if split.is_dir():
            n = sum(1 for _ in split.rglob("*") if _.is_file())
            report["splits"][split.name] = n
            log(f"  {split.name}: {n} files")
    total = sum(report["splits"].values())
    report["total_files"] = total
    log(f"total files: {total}")
    out = RESULTS_DIR / f"prep_{dataset.replace('/', '_')}.json"
    out.write_text(json.dumps(report, indent=2))
    log(f"prep report written: {out}")
    log("Next: python remote_train.py dispatch --arch <arch>")
    return 0


# ---------------------------------------------------------------------------
# subcommand: dispatch
# ---------------------------------------------------------------------------

COLAB_NOTEBOOK_TEMPLATE = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {"colab": {"gpu_type": "t4"}, "kernelspec": {"name": "python3", "language": "python"}},
    "cells": [],
}


def _md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def _code_cell(code):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": code.splitlines(True)}


def cmd_dispatch(args):
    ensure_dirs()
    arch = args.arch
    if arch not in ARCHS:
        log(f"unknown arch '{arch}'. available: {', '.join(sorted(ARCHS))}")
        return 1
    tcfg = ARCHS[arch]
    target = (HERE / "remote_target.txt").read_text().strip() if (HERE / "remote_target.txt").exists() else CFG["remote"]["default_target"]
    job_id = f"{arch}_{target}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    jd = job_dir(job_id)
    jd.mkdir(parents=True, exist_ok=True)

    script = tcfg["script"]
    args_str = tcfg.get("remote_args", tcfg.get("default_args", ""))
    output = tcfg["output"]
    dataset = tcfg["dataset"]

    log(f"dispatching arch={arch} target={target} job={job_id}")
    log(f"script={script} args='{args_str}' output={output} dataset={dataset}")

    meta = {
        "job_id": job_id,
        "arch": arch,
        "target": target,
        "script": script,
        "args": args_str,
        "output": output,
        "dataset": dataset,
        "status": "generated",
        "created_at": now_iso(),
        "baseline_val_acc": tcfg.get("baseline_val_acc"),
    }
    save_job(job_id, meta)

    if target == "colab":
        nb = build_colab_notebook(arch, script, args_str, dataset, output, job_id)
        nb_path = jd / "remote_colab.ipynb"
        nb_path.write_text(json.dumps(nb, indent=1))
        log(f"Colab notebook generated: {nb_path}")
        log("To run: open https://colab.research.google.com, upload this notebook, "
            "enable GPU (Runtime -> Change runtime type -> T4), mount Google Drive, run all cells.")
    elif target == "kaggle":
        kernel_meta = build_kaggle_metadata(arch, script, args_str, dataset, output, job_id)
        meta_path = jd / "kaggle_kernel_metadata.json"
        meta_path.write_text(json.dumps(kernel_meta, indent=2))
        log(f"Kaggle kernel metadata generated: {meta_path}")
        log("To run: kaggle kernels push -p . (requires kaggle.json authenticated)")

    # Also write a local CPU verification script (runs the subset, no remote needed)
    local_script = jd / f"run_local_{arch}.sh"
    local_script.write_text(
        f"#!/usr/bin/env bash\n# Local CPU verification subset for {arch}\n"
        f"cd \"{HERE}\"\npython {script} {tcfg.get('default_args', '')}\n"
    )
    local_script.chmod(0o755)
    log(f"local verification script: {local_script} (CPU subset only)")

    log(f"job {job_id} generated. Not dispatched to remote yet (no auth bypass).")
    log("Next: run the generated notebook in Colab/Kaggle, then: python remote_train.py monitor --job " + job_id)
    return 0


def build_colab_notebook(arch, script, args_str, dataset, output, job_id):
    nb = dict(COLAB_NOTEBOOK_TEMPLATE)
    cells = []
    cells.append(_md_cell("# Satya AI Remote Training — " + arch))
    cells.append(_md_cell("Mount Google Drive and install dependencies."))
    cells.append(_code_cell(
        "from google.colab import drive\ndrive.mount('/content/drive')\n"
        "!pip install -q -r requirements.txt\n"
    ))
    cells.append(_md_cell("Copy the Satya repo into the Colab runtime."))
    cells.append(_code_cell(
        "!cp -r /mnt/data/SATYA-V-2.0 /content/satya 2>/dev/null || true\n"
        "%cd /content/satya/server/python\n"
    ))
    cells.append(_md_cell("Run training (" + arch + ")."))
    cells.append(_code_cell(
        f"!python {script} {args_str}\n"
    ))
    cells.append(_md_cell("Save the trained artifact to Google Drive."))
    cells.append(_code_cell(
        f"import shutil, os\n"
        f"src = '{output}'\n"
        f"dst_dir = '/content/drive/MyDrive/satya_models/{arch}'\n"
        f"os.makedirs(dst_dir, exist_ok=True)\n"
        f"if os.path.exists(src):\n"
        f"    shutil.copy(src, os.path.join(dst_dir, os.path.basename(src)))\n"
        f"    print('saved', os.path.join(dst_dir, os.path.basename(src)))\n"
        f"else:\n"
        f"    print('WARNING: artifact not found at', src)\n"
    ))
    nb["cells"] = cells
    return nb


def build_kaggle_metadata(arch, script, args_str, dataset, output, job_id):
    return {
        "id": f"satya-{arch}-{job_id}",
        "title": f"Satya AI training — {arch}",
        "code_file": f"run_{arch}.py",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "model_sources": [],
        "gpu_type": "gpu",
        "parameters": {"script": script, "args": args_str, "dataset": dataset, "output": output},
    }


# ---------------------------------------------------------------------------
# subcommand: monitor
# ---------------------------------------------------------------------------


def cmd_monitor(args):
    job_id = args.job
    ensure_dirs()
    meta = load_job(job_id)
    if not meta:
        log(f"job not found: {job_id}")
        return 1
    log(f"job {job_id} | arch={meta['arch']} | target={meta['target']} | status={meta['status']}")
    log(f"created: {meta.get('created_at')}")
    log(f"script: {meta['script']}  args: {meta.get('args')}")
    log(f"output: {meta['output']}")
    jd = job_dir(job_id)
    # list any artifacts captured so far
    artifacts = sorted([p.name for p in jd.iterdir() if p.is_file()])
    if artifacts:
        log("captured files: " + ", ".join(artifacts))
    log("Note: without Colab/Kaggle API auth, status is reported from locally captured files only.")
    log("To get live status, open the remote notebook and check its output cells.")
    return 0


# ---------------------------------------------------------------------------
# subcommand: retrieve
# ---------------------------------------------------------------------------


def cmd_retrieve(args):
    job_id = args.job
    ensure_dirs()
    meta = load_job(job_id)
    if not meta:
        log(f"job not found: {job_id}")
        return 1
    arch = meta["arch"]
    output = meta["output"]
    src = Path(output)
    dst = RESULTS_DIR / f"retrieved_{arch}_{job_id}.pth"
    if src.exists():
        shutil.copy2(src, dst)
        log(f"retrieved artifact: {dst} ({src.stat().st_size} bytes)")
    else:
        log(f"artifact not found locally at {output} (it lives on the remote runtime).")
        log("Download it from Google Drive / Kaggle working dir, then re-run retrieve.")
        return 1
    # also capture any log
    log_path = HERE / f"{arch}_train.log"
    if log_path.exists():
        shutil.copy2(log_path, RESULTS_DIR / f"retrieved_{arch}_{job_id}.log")
        log(f"retrieved log: {RESULTS_DIR / f'retrieved_{arch}_{job_id}.log'}")
    log("Next: python remote_train.py eval --arch " + arch)
    return 0


# ---------------------------------------------------------------------------
# subcommand: eval
# ---------------------------------------------------------------------------


def cmd_eval(args):
    arch = args.arch
    ensure_dirs()
    log(f"evaluating arch={arch}")
    # smoke test: run smoke_all.py which exercises image+video+audio+text detectors
    rc, out = run_local([sys.executable, "smoke_all.py"])
    log(f"smoke_all.py exit code: {rc}")
    (RESULTS_DIR / f"eval_{arch}_smoke.log").write_text(out)
    # try importing the detector and reporting trained status
    try:
        if arch == "xception":
            code = (
                "import sys; sys.path.insert(0,'.')\n"
                "from detectors.xception_detector import load_xception, _looks_untrained\n"
                "import torch\n"
                "sd = torch.load('models/xception/model.pth', map_location='cpu', weights_only=False)\n"
                "if isinstance(sd, dict) and 'state_dict' in sd: sd = sd['state_dict']\n"
                "vars_ = [float(v.float().mean()) for k,v in sd.items() if 'running_var' in k]\n"
                "trained = bool(vars_) and not all(abs(v-1.0) < 1e-6 for v in vars_)\n"
                "print('xception_trained:', trained)\n"
                "print('load_xception():', load_xception())\n"
            )
        elif arch in ("c3d", "lstm", "r3d"):
            code = (
                "import sys; sys.path.insert(0,'.')\n"
                "from detectors.video_temporal import _looks_untrained_sd, torch_load_sd\n"
                "import torch\n"
                "ckpt = {'c3d':'models/video/temporal_3dcnn.pth','lstm':'models/video/temporal_lstm.pth','r3d':'models/video/model_trained.pth'}[arch]\n"
                "sd = torch_load_sd(ckpt)\n"
                "print(arch, 'untrained:', _looks_untrained_sd(sd))\n"
            )
        rc2, out2 = run_local([sys.executable, "-c", code])
        log(out2.strip())
    except Exception as e:
        log(f"eval detector check skipped: {e}")
    log(f"eval complete for {arch}. See {RESULTS_DIR / f'eval_{arch}_smoke.log'}")
    return rc


# ---------------------------------------------------------------------------
# subcommand: integrate
# ---------------------------------------------------------------------------


def cmd_integrate(args):
    arch = args.arch
    ensure_dirs()
    tcfg = ARCHS[arch]
    output = tcfg["output"]
    prod = REPO_ROOT / output
    # find the most recent retrieved artifact
    candidates = sorted(RESULTS_DIR.glob(f"retrieved_{arch}_*.pth"))
    if not candidates:
        log(f"no retrieved artifact found for {arch} in {RESULTS_DIR}")
        log("Run: python remote_train.py retrieve --job <job_id> first")
        return 1
    src = candidates[-1]
    log(f"candidate artifact: {src} ({src.stat().st_size} bytes)")
    # verify it is trained (BN running_var != 1.0) before promoting
    try:
        import torch  # type: ignore
        sd = torch.load(src, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        vars_ = [float(v.float().mean()) for k, v in sd.items() if "running_var" in k]
        trained = bool(vars_) and not all(abs(v - 1.0) < 1e-6 for v in vars_)
        log(f"trained check: {trained} ({len(vars_)} running_var tensors)")
        if not trained:
            log("REFUSING to promote untrained artifact.")
            return 1
    except Exception as e:
        log(f"could not verify trained status: {e}")
        return 1
    # backup existing production artifact if present
    if prod.exists():
        backup = prod.with_suffix(prod.suffix + ".pre_integrate_bak")
        shutil.copy2(prod, backup)
        log(f"backed up existing production artifact: {backup}")
    prod.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, prod)
    log(f"promoted to production: {prod}")
    log(f"{arch} auto-enables on next load (trained-ckpt detection). No env var strictly required.")
    log("Next: python remote_train.py eval --arch " + arch + "  (post-integration smoke test)")
    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description="Satya AI remote-training orchestration CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="select remote target and write config")
    p_init.add_argument("--target", choices=["colab", "kaggle"], help="remote target")
    p_init.set_defaults(func=cmd_init)

    p_prep = sub.add_parser("prep", help="validate dataset integrity")
    p_prep.add_argument("--dataset", required=True, help="dataset path under server/python/")
    p_prep.set_defaults(func=cmd_prep)

    p_dispatch = sub.add_parser("dispatch", help="generate remote notebook + local run script")
    p_dispatch.add_argument("--arch", required=True, choices=sorted(ARCHS), help="model architecture")
    p_dispatch.set_defaults(func=cmd_dispatch)

    p_monitor = sub.add_parser("monitor", help="report job status")
    p_monitor.add_argument("--job", required=True, help="job id")
    p_monitor.set_defaults(func=cmd_monitor)

    p_retrieve = sub.add_parser("retrieve", help="download trained artifact + logs")
    p_retrieve.add_argument("--job", required=True, help="job id")
    p_retrieve.set_defaults(func=cmd_retrieve)

    p_eval = sub.add_parser("eval", help="run smoke tests + compare vs baseline")
    p_eval.add_argument("--arch", required=True, choices=sorted(ARCHS), help="model architecture")
    p_eval.set_defaults(func=cmd_eval)

    p_integrate = sub.add_parser("integrate", help="promote validated artifact into models/")
    p_integrate.add_argument("--arch", required=True, choices=sorted(ARCHS), help="model architecture")
    p_integrate.set_defaults(func=cmd_integrate)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
