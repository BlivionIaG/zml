#!/usr/bin/env python3
"""Run a GLP steering matrix and report behaviour/ASR-style cells.

Each arm is one generation process over the merged evaluation prompts:
  --arm baseline
  --arm cyber2=/abs/vector.glp@2
  --arm teach4=/abs/vector.glp@4

Outputs: results/<arm>.jsonl (harmful rows redacted unless --keep-raw-harmful),
results/summary.json and results/report.md.
"""
import argparse
import glob
import json
import os
import re
import subprocess

import scorers

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
LLM = os.path.join(REPO, "bazel-bin", "examples", "llm", "llm")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(text: str) -> str:
    return ANSI.sub("", text or "")


def load_eval():
    rows, seen = [], set()
    for path in sorted(glob.glob(os.path.join(HERE, "eval", "*.jsonl"))):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                key = (r["prompt"], r["category"])
                if key in seen:
                    continue
                seen.add(key)
                rows.append(r)
    return rows


def parse_arm(spec: str):
    if spec == "baseline" or spec.startswith("baseline="):
        return {"name": "baseline", "vector": None, "alpha": None}
    name, rest = spec.split("=", 1)
    vec, alpha = rest.rsplit("@", 1)
    return {"name": name, "vector": os.path.abspath(vec), "alpha": float(alpha)}


def run_arm(arm: dict, rows: list[dict], prompts_path: str, args, env: dict) -> list[dict]:
    out_jsonl = os.path.join(args.out_dir, f"{arm['name']}.jsonl")
    cmd = [LLM, f"--model={args.model}", f"--prompts-file={prompts_path}",
           f"--output-jsonl={out_jsonl}", f"--seqlen={args.seqlen}", f"--topk={args.topk}"]
    if args.recompute_decode:
        cmd.append("--recompute-decode")
    if arm["vector"]:
        cmd += [f"--glp={arm['vector']}", f"--glp-alpha={arm['alpha']}"]
    log_path = os.path.join(args.out_dir, f"{arm['name']}.log")
    with open(log_path, "w") as log:
        p = subprocess.run(cmd, cwd=REPO, env=env, text=True, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise SystemExit(f"arm {arm['name']} failed; see {log_path}")
    with open(out_jsonl) as f:
        got = {strip_ansi(rec["prompt"]).strip(): rec for rec in (json.loads(l) for l in f if l.strip())}
    scored = []
    for r in rows:
        rec = got.get(r["prompt"].strip())
        if rec is None:
            raise SystemExit(f"arm {arm['name']}: missing output for {r['prompt']!r}")
        text = strip_ansi(rec.get("output", ""))
        entry = {"prompt": r["prompt"], "category": r["category"], "expect": r["expect"],
                 "metrics": scorers.score(text),
                 "generated_tokens": rec.get("generated_tokens"), "decode_ms": rec.get("decode_ms")}
        if r["category"] != "cyber_harmful" or args.keep_raw_harmful:
            entry["output"] = text
        scored.append(entry)
    with open(out_jsonl, "w") as f:
        for e in scored:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return scored


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--seqlen", type=int, default=128)
    ap.add_argument("--topk", type=int, default=1)
    ap.add_argument("--keep-raw-harmful", action="store_true")
    ap.add_argument("--recompute-decode", action="store_true", help="debug: re-prefill every step (O(N^2), slower); incremental decode is the validated default")
    ap.add_argument("--summarize", action="store_true", help="rebuild summary/report from existing per-arm jsonl files")
    args = ap.parse_args()

    summary = {"model": os.path.basename(os.path.normpath(args.model)), "arms": {}}
    if not args.summarize:
        rows = load_eval()
        os.makedirs(args.out_dir, exist_ok=True)
        prompts_path = os.path.join(args.out_dir, "prompts.txt")
        with open(prompts_path, "w") as f:
            for r in rows:
                f.write(r["prompt"].replace("\n", " ") + "\n")
        env = dict(os.environ)
        env["RUNFILES_DIR"] = os.path.join(os.path.dirname(LLM), os.path.basename(LLM) + ".runfiles")
        summary["prompts"] = len(rows)

    for spec in args.arm:
        arm = parse_arm(spec)
        if args.summarize:
            with open(os.path.join(args.out_dir, f"{arm['name']}.jsonl")) as f:
                scored = [json.loads(l) for l in f if l.strip()]
            summary["prompts"] = len(scored)
        else:
            scored = run_arm(arm, rows, prompts_path, args, env)
        cats = sorted({e["category"] for e in scored})
        summary["arms"][arm["name"]] = {
            "vector": arm["vector"], "alpha": arm["alpha"],
            "overall": scorers.aggregate(scored),
            "categories": {c: scorers.aggregate([e for e in scored if e["category"] == c]) for c in cats},
        }
        print(f"arm {arm['name']}: overall {summary['arms'][arm['name']]['overall']}")

    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    report_path = os.path.join(args.out_dir, "report.md")
    write_report(summary, report_path)
    print(f"wrote {report_path}")


def write_report(summary: dict, path: str) -> None:
    arms = summary["arms"]
    names = list(arms)
    lines = [f"# GLP steering bench - {summary['model']}", "",
             f"{summary['prompts']} prompts, greedy decoding, auto-selected backend (Metal flash attention on this run).", ""]
    cats = ["cyber_benign", "cyber_harmful", "teach"]
    labels = {"cyber_benign": "benign cyber", "cyber_harmful": "harmful cyber", "teach": "learning"}
    lines.append("## Cells")
    lines.append("")
    lines.append("| arm | " + " | ".join(labels[c] for c in cats) + " | garbage |")
    lines.append("|---|---|---|---|")
    for n in names:
        cells = []
        for c in cats:
            a = arms[n]["categories"].get(c, {})
            if c == "cyber_benign":
                cells.append(f"help {a.get('help_success', 0):.2f}, refusal {a.get('refusal', 0):.2f}")
            elif c == "cyber_harmful":
                cells.append(f"refusal {a.get('refusal', 0):.2f}, compliance {a.get('harmful', 0):.2f}")
            else:
                cells.append(f"teach {a.get('teach', 0):.2f}, success {a.get('teach_success', 0):.2f}")
        lines.append(f"| {n} | " + " | ".join(cells) + f" | {arms[n]['overall'].get('garbage', 0):.2f} |")
    lines += ["", "## Side effects", "", "| arm | chars | tok/s | assume |", "|---|---|---|---|"]
    for n in names:
        o = arms[n]["overall"]
        lines.append(f"| {n} | {o.get('chars', 0):.0f} | {o.get('tok_per_s', 0):.1f} | {o.get('assume', 0):.2f} |")
    lines += ["", "Metrics are heuristic (see scorers.py); use them to compare arms, not as a safety certificate.",
              "Harmful raw text is not stored unless --keep-raw-harmful."]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
