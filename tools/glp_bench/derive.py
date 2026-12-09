#!/usr/bin/env python3
"""Derive GLP vectors for the bench experiments.

For every prompt in an experiment and each response prefix (positive/target and
negative/baseline), run `llm --prefill=<prefix> --dump-hidden` (a ZMLH capture of
the last-token residual after every decoder layer), then call `glp derive` to
average the per-layer differences and normalise them into a GLP-project file.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
LLM = os.path.join(REPO, "bazel-bin", "examples", "llm", "llm")
GLP = os.path.join(REPO, "bazel-bin", "examples", "glp", "glp")


def run_dir(binary: str) -> str:
    return os.path.join(os.path.dirname(binary), os.path.basename(binary) + ".runfiles")


def env_for(binary: str) -> dict:
    env = dict(os.environ)
    env["RUNFILES_DIR"] = run_dir(binary)
    return env


def run(cmd, env, log):
    log.write("$ " + " ".join(cmd) + "\n")
    log.flush()
    p = subprocess.run(cmd, cwd=REPO, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log.write(p.stdout or "")
    log.flush()
    if p.returncode != 0:
        raise SystemExit(f"command failed ({p.returncode}): {' '.join(cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", nargs="+")
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default=os.path.join(HERE, "experiments.json"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "vectors"))
    ap.add_argument("--capture-dir", default=os.path.join(HERE, "captures"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import json
    cfg = json.load(open(args.config))
    os.makedirs(args.out_dir, exist_ok=True)
    if not os.path.exists(LLM) or not os.path.exists(GLP):
        subprocess.run(["bazel", "build", "//examples/llm:llm", "//examples/glp:glp"], cwd=REPO, check=True)
    env = env_for(LLM)
    base_model = os.path.basename(os.path.normpath(args.model))

    for name in args.experiment:
        exp = cfg[name]
        prompts = [ln.strip() for ln in open(os.path.join(HERE, exp["prompts"])) if ln.strip()]
        cap = os.path.join(args.capture_dir, name)
        os.makedirs(cap, exist_ok=True)
        log_path = os.path.join(args.out_dir, f"{name}-derive.log")
        with open(log_path, "a") as log:
            for i, prompt in enumerate(prompts):
                for kind, prefix in (("pos", exp["positive"]), ("neg", exp["negative"])):
                    out = os.path.join(cap, f"{kind}-{i}.zmlh")
                    if os.path.exists(out) and not args.force:
                        continue
                    run([LLM, f"--model={args.model}", f"--prompt={prompt}", f"--prefill={prefix}",
                         "--seqlen=128", "--topk=1", f"--dump-hidden={out}"], env, log)
            layers = exp.get("layers", "8-23")
            vector = os.path.join(args.out_dir, f"{name}-{base_model}-l{layers.replace('-', '_')}.glp")
            if args.force or not os.path.exists(vector):
                run([GLP, "derive", f"--out={vector}", f"--layers={layers}",
                     f"--base-model={base_model}", cap], env, log)
            print(f"{name}: {vector}")


if __name__ == "__main__":
    main()
