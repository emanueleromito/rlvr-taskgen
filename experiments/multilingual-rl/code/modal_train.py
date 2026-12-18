"""Report part 2 on Modal: GRPO English-only vs English + all languages, then the language-gap eval.

This costs money. Nothing here runs unless you call `modal run`.

    modal run --detach experiments/multilingual-rl/code/modal_train.py --arm multi --steps 20 --eval-n 1 --tag -timing  # timed test
    modal run --detach experiments/multilingual-rl/code/modal_train.py --arm none     # arm A: the base model, no RL
    modal run --detach experiments/multilingual-rl/code/modal_train.py --arm en       # arm B
    modal run --detach experiments/multilingual-rl/code/modal_train.py --arm multi    # arm C
    modal volume get rlvr-taskgen-eval /train-<arm><tag> _local/out/modal_train

Each arm writes to the volume under train-<arm><tag>/: train_rows.jsonl, rewards.jsonl,
log_history.json, model/ (not fetched by default) and eval/ (completions.jsonl, summary.json).
The eval is non-thinking, greedy, on held-out items (seed + 10_000_000), same as part 1 otherwise.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[3]
REMOTE = "/root/rlvr-taskgen"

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
def run(arm: str, train_args: list[str], eval_args: list[str], tag: str) -> str:
    import os
    import urllib.request

    from huggingface_hub import snapshot_download

    os.environ["HF_HOME"] = "/vol/hf"
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONPATH": f"{REMOTE}:{REMOTE}/envs/rlvr_taskgen_env"}
    base = snapshot_download(BASE[0], revision=BASE[1])
    out = Path(f"/vol/train-{arm}{tag}")
    out.mkdir(parents=True, exist_ok=True)
    times = {}
    model = base
    if arm != "none":
        t0 = time.time()
        _sh(["python", f"{REMOTE}/experiments/multilingual-rl/code/train_grpo.py", "--model", base, "--arm", arm,
             "--out", str(out), *train_args], env)
        times["train_s"] = round(time.time() - t0)
        model = str(out / "model")
    if eval_args:
        lid = Path("/vol/lid.176.bin")
        if not lid.exists():
            urllib.request.urlretrieve(LID_URL, lid)
        t0 = time.time()
        _sh(["python", f"{REMOTE}/experiments/multilingual-rl/code/eval_lang_gap.py", "--model", model, "--out", str(out / "eval"),
             "--lid", str(lid), *eval_args], env)
        times["eval_s"] = round(time.time() - t0)
    (out / "times.json").write_text(str(times) + "\n")
    volume.commit()
    return f"{arm}{tag}: {times}"


@app.local_entrypoint()
def main(arm: str, steps: int = 300, n_items: int = 240, eval_n: int = 10, seed: int = 42,
         max_tokens: int = 1024, tag: str = ""):
    if arm not in ("none", "en", "multi"):
        raise SystemExit("--arm must be none, en or multi")
    train_args = ["--max-steps", str(steps), "--n-items", str(n_items), "--seed", str(seed)]
    eval_args = (["--n", str(eval_n), "--seed", str(seed), "--languages", "all", "--max-tokens", str(max_tokens)]
                 if eval_n else [])
    print(run.remote(arm, train_args, eval_args, tag))
