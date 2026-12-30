"""GRPO on Modal with the same problems in different languages, then the evals.

This costs money. Nothing here runs unless you call `modal run`.

    modal run --detach experiments/multilingual-rl/code/modal_train.py --arm none                          # base model, no RL
    modal run --detach experiments/multilingual-rl/code/modal_train.py --arm en --train-seed 1 --tag -s1   # English only
    modal run --detach experiments/multilingual-rl/code/modal_train.py --arm multi --train-seed 1 --tag -s1  # all languages
    modal run --detach experiments/multilingual-rl/code/modal_train.py --arm half --train-seed 1 --tag -s1   # half English
    modal volume get rlvr-taskgen-eval /train-<arm><tag> _local/out/modal_train

Add `--spawn` to start a run and return at once (to start several runs side by side).

`--seed` fixes the training problems (shared by every arm and training seed) and the eval items
(seed + 10_000_000). Each run writes to the volume under train-<arm><tag>/: train_rows.jsonl,
rewards.jsonl, log_history.json, times.json and one directory per eval (completions.jsonl, summary.json):
eval/ (the trained tasks), eval_heldout/ (ten tasks not trained on) and eval_gsm8kx/ (eval_gsm8kx.py).
Evals are non-thinking and greedy. Set an eval's size to 0 to skip it. Weights are deleted after the evals.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import modal

REMOTE = "/root/rlvr-taskgen"
_parents = Path(__file__).resolve().parents
ROOT = _parents[3] if len(_parents) > 3 else Path(REMOTE)  # in the container this file sits in /root

VLLM_VERSION = "0.35.0"  # trl 1.20.0 needs vllm>=0.23,<0.36
TRL_VERSION = "1.20.0"
FASTTEXT = "fasttext-wheel==0.9.2"
GPU = "L4"
BASE = ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd")  # apache-2.0, pre-trained only
LID_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", f"trl=={TRL_VERSION}", FASTTEXT)
    .add_local_dir(ROOT, REMOTE, copy=True, ignore=["_local", ".git", "**/__pycache__", ".claude"])
    .run_commands(f"pip install -e {REMOTE}")
)
volume = modal.Volume.from_name("rlvr-taskgen-eval", create_if_missing=True)
app = modal.App("rlvr-taskgen-train", image=image)


def _sh(cmd: list[str], env: dict) -> None:
    proc = subprocess.Popen(cmd, env=env)
    while True:  # commit every 2 minutes so partial output survives a stop
        try:
            rc = proc.wait(timeout=120)
            break
        except subprocess.TimeoutExpired:
            volume.commit()
    volume.commit()
    if rc:
        raise RuntimeError(f"{cmd[1]} exited with {rc}")


@app.function(gpu=GPU, volumes={"/vol": volume}, timeout=6 * 3600)
def run(arm: str, train_args: list[str], evals: dict[str, list[str]], tag: str) -> str:
    import os
    import urllib.request

    from huggingface_hub import snapshot_download

    os.environ["HF_HOME"] = "/vol/hf"
    env = {
        **os.environ,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONPATH": f"{REMOTE}:{REMOTE}/envs/rlvr_taskgen_env",
    }
    code = f"{REMOTE}/experiments/multilingual-rl/code"
    base = snapshot_download(BASE[0], revision=BASE[1])
    out = Path(f"/vol/train-{arm}{tag}")
    out.mkdir(parents=True, exist_ok=True)
    times = {}
    model = base
    if arm != "none":
        t0 = time.time()
        _sh(["python", f"{code}/train_grpo.py", "--model", base, "--arm", arm, "--out", str(out), *train_args], env)
        times["train_s"] = round(time.time() - t0)
        model = str(out / "model")
    lid = Path("/vol/lid.176.bin")
    if evals and not lid.exists():
        urllib.request.urlretrieve(LID_URL, lid)
    for name, args in evals.items():
        t0 = time.time()
        if name == "eval_gsm8kx":
            cmd = ["python", f"{code}/eval_gsm8kx.py", "--data", "/vol/gsm8kx"]
        else:
            cmd = ["python", f"{code}/eval_lang_gap.py", "--lid", str(lid)]
        _sh([*cmd, "--model", model, "--out", str(out / name), *args], env)
        times[f"{name}_s"] = round(time.time() - t0)
    (out / "times.json").write_text(json.dumps(times) + "\n")
    if arm != "none":
        shutil.rmtree(out / "model")  # the evals are done; weights are not kept
    volume.commit()
    return f"{arm}{tag}: {times}"


@app.local_entrypoint()
def main(
    arm: str,
    steps: int = 200,
    n_items: int = 240,
    seed: int = 42,
    train_seed: int = 42,
    min_reasoning_chars: int = 0,
    mask_truncated: bool = False,
    eval_n: int = 30,
    heldout_n: int = 30,
    gsm_n: int = 250,
    max_tokens: int = 1024,
    tag: str = "",
    spawn: bool = False,
):
    if arm not in ("none", "en", "multi", "half"):
        raise SystemExit("--arm must be none, en, multi or half")
    train_args = [
        "--max-steps",
        str(steps),
        "--n-items",
        str(n_items),
        "--seed",
        str(seed),
        "--train-seed",
        str(train_seed),
        "--min-reasoning-chars",
        str(min_reasoning_chars),
    ]
    if mask_truncated:
        train_args.append("--mask-truncated")
    common = ["--seed", str(seed), "--max-tokens", str(max_tokens)]
    evals = {}
    if eval_n:
        evals["eval"] = ["--n", str(eval_n), "--languages", "all", *common]
    if heldout_n:
        evals["eval_heldout"] = ["--n", str(heldout_n), "--languages", "all", "--tasks", "heldout", *common]
    if gsm_n:
        evals["eval_gsm8kx"] = ["--n", str(gsm_n), *common]
    if spawn:  # return at once; with --detach the run goes on without this process
        print("spawned", run.spawn(arm, train_args, evals, tag).object_id)
    else:
        print(run.remote(arm, train_args, evals, tag))
