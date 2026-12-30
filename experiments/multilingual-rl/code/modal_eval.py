"""Run eval_lang_gap.py on Modal GPUs (part 1: is there a language gap?).

This costs money. Nothing here runs unless you call `modal run`.

    modal run experiments/multilingual-rl/code/modal_eval.py --check                # CPU self-check of the image, no GPU
    modal run experiments/multilingual-rl/code/modal_eval.py                        # all three pinned models
    modal run experiments/multilingual-rl/code/modal_eval.py --models qwen3-0.6b --n 10   # small pilot
    modal volume get rlvr-taskgen-eval / _local/out/modal_eval     # fetch results

Use `modal run --detach` for long runs: without it, the job stops when the local command
stops. Generations are saved per task and the volume is committed every 2 minutes, so the
same command run again after a stop resumes from the last saved task.

Each model writes completions.jsonl and summary.json (with SHA-256s printed in the log)
to the volume under <model-key>/. Same seed and arguments as a local run of
eval_lang_gap.py, so the numbers can be re-run.

Language ID uses fastText lid.176 (CC BY-SA 3.0, Facebook). It is downloaded into the
volume only when --lid is set; it is a measurement tool, nothing from it enters the data.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[3]
REMOTE = "/root/rlvr-taskgen"

# Verify before a run: latest on PyPI when written (2026-12-17). Not tested on Modal yet.
VLLM_VERSION = "0.35.0"
FASTTEXT = "fasttext-wheel==0.9.2"
GPU = "L4"

MODELS = {  # all apache-2.0, pinned by commit
    "qwen3-0.6b": "Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "qwen3-4b": "Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c",
}
LID_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", FASTTEXT)
    .add_local_dir(ROOT, REMOTE, copy=True, ignore=["_local", ".git", "**/__pycache__", ".claude"])
    .run_commands(f"pip install -e {REMOTE}")
)
volume = modal.Volume.from_name("rlvr-taskgen-eval", create_if_missing=True)
app = modal.App("rlvr-taskgen-eval", image=image)


def _run(out_dir: str, extra: list[str], use_lid: bool) -> str:
    import os
    import urllib.request

    os.environ["HF_HOME"] = "/vol/hf"
    cmd = ["python", f"{REMOTE}/experiments/multilingual-rl/code/eval_lang_gap.py", "--out", out_dir, *extra]
    if use_lid:
        lid = Path("/vol/lid.176.bin")
        if not lid.exists():
            urllib.request.urlretrieve(LID_URL, lid)
        cmd += ["--lid", str(lid)]
    env = {**os.environ, "PYTHONPATH": f"{REMOTE}:{REMOTE}/envs/rlvr_taskgen_env"}
    # output streams to the Modal log, so a failure shows its traceback; commit the volume every
    # 2 minutes so per-task generations survive a stop or timeout (a rerun then resumes)
    proc = subprocess.Popen(cmd, env=env)
    while True:
        try:
            rc = proc.wait(timeout=120)
            break
        except subprocess.TimeoutExpired:
            volume.commit()
    volume.commit()
    if rc:
        raise RuntimeError(f"eval_lang_gap.py exited with {rc}")
    return (Path(out_dir) / "summary.json").read_text(encoding="utf-8")


@app.function(gpu=GPU, volumes={"/vol": volume}, timeout=3 * 3600)
def evaluate(key: str, extra: list[str], use_lid: bool, tag: str = "") -> str:
    return _run(f"/vol/{key}{tag}", ["--model", MODELS[key], *extra], use_lid)


@app.function(volumes={"/vol": volume}, timeout=1800)
def selftest(use_lid: bool) -> str:
    """CPU only: gold answers, a few items, checks the image before paying for a GPU."""
    return _run("/vol/selftest", ["--backend", "gold", "--n", "2"], use_lid)


@app.local_entrypoint()
def main(
    models: str = ",".join(MODELS),
    n: int = 50,
    seed: int = 42,
    tasks: str = "",
    languages: str = "all",
    lid: bool = True,
    thinking: bool = False,
    check: bool = False,
    max_tokens: int = 0,
    tag: str = "",
):
    if check:
        print(selftest.remote(lid)[:2000])
        return
    extra = ["--n", str(n), "--seed", str(seed), "--languages", languages]
    if tasks:
        extra += ["--tasks", tasks]
    if thinking:  # Qwen3 model card: no greedy decoding in thinking mode
        extra += ["--thinking", "--temperature", "0.6", "--top-p", "0.95", "--top-k", "20"]
    if max_tokens:
        extra += ["--max-tokens", str(max_tokens)]
    keys = [k.strip() for k in models.split(",") if k.strip()]
    unknown = [k for k in keys if k not in MODELS]
    if unknown:
        raise SystemExit(f"unknown model keys {unknown}; choose from {list(MODELS)}")
    for key, out in zip(keys, evaluate.starmap([(k, extra, lid, tag) for k in keys])):
        print(f"== {key}\n{out[:2000]}")
