#!/usr/bin/env python3
"""Feasibility: can spare PP time absorb the shadow-KV cost?

Two questions, one dataset.

E1 (occupancy): during a real agentic episode, how idle is each pipeline
stage? A stage computes its own layers, hands off, then waits for the ring to
come round. That wait is the slack EV wants to spend on preparing redundant
state.

E2 (coverage): is that slack bigger than the shadow pass it would have to
hide? Shadow cost is measured, not modelled, and it is a variable rather than
a constant: DLLAMA_REDUNDANT_BOUNDARY_DEPTH sets how many layers get a
redundant copy, so the required preparation scales with the reservation size.

Per token and per node this records:
    wall      token wall time on that node
    exec      its compute
    sync      its synchronisation
    idle_avail = wall - exec        everything not spent computing
    idle_strict = wall - exec - sync  the part where it is not even peer-blocked
and per episode:
    tool_wait   total time no stage could compute
    shadow      measured cost of the bubble shadow pass

The ratios that matter:
    idle_avail  / shadow        > 1 means the shadow pass fits inside one token
    (tool_wait + idle_avail) / shadow

Usage:
    python3 e_occupancy.py --model 3b --scenarios web_search,write,bash,code_review
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import time

DLLAMA = "/home/byh/B01/EdgeVisor-wansongcc/EdgeVisor/dllama"
BASE_PORT = 9992
N_WORKERS = 3

MODELS = {
    "3b": {
        "model": "/home/byh/B01/models/llama3.2_3b_instruct_q40/dllama_model_llama3.2-3b-instruct_q40.m",
        "tokenizer": "/home/byh/B01/models/llama3.1_instruct_q40/dllama_tokenizer_llama_3_1.t",
        "stage_size": 7,
        "n_layers": 28,
    },
    "8b": {
        "model": "/home/byh/B01/models/qwen3_8b_q40/dllama_model_qwen3_8b_q40.m",
        "tokenizer": "/home/byh/B01/models/qwen3_8b_q40/dllama_tokenizer_qwen3_8b.t",
        "stage_size": 9,
        "n_layers": 36,
    },
    "14b": {
        "model": "/home/byh/B01/models/qwen3_14b_q40/dllama_model_qwen3_14b_q40.m",
        "tokenizer": "/home/byh/B01/models/qwen3_14b_q40/dllama_tokenizer_qwen3_14b.t",
        "stage_size": 10,
        "n_layers": 40,
    },
}

SCRUB = (
    "DLLAMA_EPISODE_SCRIPT",
    "DLLAMA_EPISODE_EVENT_LOG",
    "DLLAMA_EPISODE_LOG",
    "DLLAMA_BUBBLE_SHADOW_KV",
    "DLLAMA_BUBBLE_SHADOW_KV_LOG",
    "DLLAMA_BUBBLE_SHADOW_KV_DURING_FORWARD",
    "DLLAMA_BUBBLE_SHADOW_KV_ASYNC",
    "DLLAMA_RUNTIME_REDUNDANT_SEG_ENABLED",
    "DLLAMA_RUNTIME_ACTIVE_SEG_ENABLED",
    "DLLAMA_RUNTIME_REDUNDANT_BOUNDARY_LAYERS",
    "DLLAMA_REDUNDANT_BOUNDARY_BUDGET",
    "DLLAMA_REDUNDANT_BOUNDARY_DEPTH",
    "DLLAMA_SCENARIO_PROBABILITIES",
    "DLLAMA_COVERAGE_POLICY",
    "EDGEVISOR_SHADOW_KV_MODE",
    "EDGEVISOR_WEIGHT_RESIDENCY",
    "EDGEVISOR_JIT_MODE",
    "DLLAMA_FAULT_SCHEDULE",
    "DLLAMA_FAULT_SCHEDULE_CALIBRATE",
    "DLLAMA_MARK_POS",
    "DLLAMA_TOKEN_TIMING_PRINT",
    "DLLAMA_TPOT_MIN_PP_GAIN_MS",
    "DLLAMA_IGNORE_EOS",
    "DLLAMA_BACKGROUND_PRECOPY",
    "DLLAMA_PIPELIVE_PATCH",
)


def wait_port(port: int, timeout_s: float = 180.0) -> bool:
    end = time.time() + timeout_s
    while time.time() < end:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.4)
    return False


def shadow_depth_for(spec: dict, fraction: float) -> int:
    """Layers per boundary side that aim at `fraction` of the model.

    The reservation is expressed as a share of the model, not a raw layer
    count, because a fixed count means wildly different things at 28, 36 and 40
    layers. The planner takes `depth` = layers per side of the covered
    boundary, and `budget` = how many boundaries; this study pins budget to one
    boundary, so nominal coverage is 2*depth layers. The achieved coverage is
    read back from the logs rather than trusted from this arithmetic.
    """
    n_layers = spec["n_layers"]
    # Every eighth of the model maps to a distinct depth, so the sweep actually
    # moves the reservation instead of landing two fractions on the same spot.
    target_layers = max(2, round(fraction * n_layers / 2.0) * 2)
    depth = max(1, target_layers // 2)
    return depth


def build_env(spec: dict, scenario: pathlib.Path, out: pathlib.Path,
              shadow_fraction: float | None) -> dict:
    env = os.environ.copy()
    for k in SCRUB:
        env.pop(k, None)
    env.update({
        "DLLAMA_EPISODE_SCRIPT": str(scenario),
        "DLLAMA_EPISODE_EVENT_LOG": str(out / "episode_events.jsonl"),
        "DLLAMA_IGNORE_EOS": "1",
        # Keep the dynamic scheduler from issuing migrations of its own; this
        # run measures occupancy, not recovery.
        "DLLAMA_TPOT_MIN_PP_GAIN_MS": "1000000000",
    })
    if shadow_fraction is not None and shadow_fraction > 0:
        depth = shadow_depth_for(spec, shadow_fraction)
        # The planner crashes when a boundary side is only 1-2 layers deep and
        # only one boundary is covered (fewer than ~8 redundant layers total).
        # Widening to two boundaries keeps the reservation size on the intended
        # fraction while staying above that floor; the achieved layer count is
        # still whatever the logs report.
        budget = 1
        if 2 * depth < 8:
            budget = 2
        # The shadow pass is the thing being hidden, so it has to actually run.
        env["DLLAMA_BUBBLE_SHADOW_KV"] = "1"
        env["DLLAMA_BUBBLE_SHADOW_KV_LOG"] = "1"
        env["DLLAMA_BUBBLE_SHADOW_KV_DURING_FORWARD"] = "1"
        env["DLLAMA_REDUNDANT_BOUNDARY_BUDGET"] = str(budget)
        env["DLLAMA_REDUNDANT_BOUNDARY_DEPTH"] = str(depth)
        env["DLLAMA_RUNTIME_REDUNDANT_BOUNDARY_LAYERS"] = str(depth)
        # Spread the prior over budgets boundaries so a wider reservation has
        # somewhere to go.
        if budget > 1:
            env["DLLAMA_SCENARIO_PROBABILITIES"] = "0.5,0.5,0.0,0.0"
        else:
            env["DLLAMA_SCENARIO_PROBABILITIES"] = "0.0,1.0,0.0,0.0"
    return env


def parse_occupancy(text: str) -> list[dict]:
    out = []
    for m in re.finditer(
        r"\[occupancy\] pos=(\d+) node=(\d+) stage=(\d+) wall_ms=([0-9.]+) "
        r"exec_ms=([0-9.]+) sync_ms=([0-9.]+) idle_avail_ms=([0-9.]+) "
        r"idle_strict_ms=([0-9.]+)", text):
        out.append({
            "pos": int(m.group(1)), "node": int(m.group(2)), "stage": int(m.group(3)),
            "wall_ms": float(m.group(4)), "exec_ms": float(m.group(5)),
            "sync_ms": float(m.group(6)), "idle_avail_ms": float(m.group(7)),
            "idle_strict_ms": float(m.group(8)),
        })
    return out


def parse_shadow(worker_texts: list[str]) -> list[dict]:
    out = []
    for text in worker_texts:
        for m in re.finditer(
            r"\[bubble-shadow-kv\].*?node=(\d+) pos=(\d+).*?layers=(\d+) .*?elapsed_us=(\d+)",
            text):
            out.append({
                "node": int(m.group(1)), "pos": int(m.group(2)),
                "layers": int(m.group(3)), "elapsed_ms": int(m.group(4)) / 1000.0,
            })
    return out


def parse_episode_events(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def run_one(model: str, spec: dict, scenario: pathlib.Path, out: pathlib.Path,
            shadow_fraction: float | None, timeout: float) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    events = out / "episode_events.jsonl"
    if events.exists():
        events.unlink()

    env = build_env(spec, scenario, out, shadow_fraction)
    workers, wlogs = [], []
    for stage in range(1, N_WORKERS + 1):
        f = (out / f"w{stage}.log").open("w")
        wlogs.append(f)
        workers.append(subprocess.Popen(
            [DLLAMA, "worker", "--port", str(BASE_PORT + stage - 1),
             "--model", spec["model"], "--gpu-index", str(stage), "--nthreads", "1"],
            stdout=f, stderr=subprocess.STDOUT, env=env))
    for stage in range(1, N_WORKERS + 1):
        if not wait_port(BASE_PORT + stage - 1):
            for w in workers:
                w.terminate()
            for f in wlogs:
                f.close()
            return {"error": "worker_listen"}

    ratios = "*".join(f"1@{spec['stage_size']}" for _ in range(N_WORKERS + 1))
    root_path = out / "root.log"
    root = root_path.open("w")
    proc = subprocess.Popen([
        DLLAMA, "inference", "--model", spec["model"], "--tokenizer", spec["tokenizer"],
        "--prompt", "placeholder", "--steps", "64", "--max-seq-len", "32768",
        "--nthreads", "1", "--gpu-index", "0",
        "--workers", *[f"127.0.0.1:{BASE_PORT + i}" for i in range(N_WORKERS)],
        "--ratios", ratios, "--verbose", "--auto",
    ], env=env, stdout=root, stderr=subprocess.STDOUT)

    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
    finally:
        root.close()
        for w in workers:
            if w.poll() is None:
                w.terminate()
        for w in workers:
            try:
                w.wait(timeout=15)
            except subprocess.TimeoutExpired:
                w.kill()
        for f in wlogs:
            f.close()

    text = root_path.read_text(errors="replace")
    occ = parse_occupancy(text)
    shadow = parse_shadow([(out / f"w{i}.log").read_text(errors="replace")
                           for i in range(1, N_WORKERS + 1)])
    evs = parse_episode_events(events)

    tool_wait_ms = sum(e.get("actual_ms", 0) for e in evs if e.get("type") == "tool_wait_end")
    tool_wait_planned = sum(e.get("planned_ms", 0) for e in evs if e.get("type") == "tool_wait_end")

    per_node = {}
    for o in occ:
        n = o["node"]
        a = per_node.setdefault(n, {"tokens": 0, "wall": 0.0, "exec": 0.0, "sync": 0.0,
                                    "idle_avail": 0.0, "idle_strict": 0.0})
        a["tokens"] += 1
        a["wall"] += o["wall_ms"]; a["exec"] += o["exec_ms"]; a["sync"] += o["sync_ms"]
        a["idle_avail"] += o["idle_avail_ms"]; a["idle_strict"] += o["idle_strict_ms"]

    total_wall_ms = max((v["wall"] for v in per_node.values()), default=0.0)
    # Sum the per-node slack over the whole episode. Each node's slack is
    # separately usable, so the pipeline-wide figure is the sum, not the max.
    sum_idle_avail = sum(v["idle_avail"] for v in per_node.values())
    sum_idle_strict = sum(v["idle_strict"] for v in per_node.values())
    shadow_total_ms = sum(s["elapsed_ms"] for s in shadow)
    shadow_per_node_mean = (shadow_total_ms / max(len(per_node), 1)) if shadow else None

    return {
        "model": model,
        "scenario": scenario.stem,
        "shadow_fraction": shadow_fraction,
        "shadow_depth": shadow_depth_for(spec, shadow_fraction) if shadow_fraction else 0,
        "model_layers": spec["n_layers"],
        "timed_out": timed_out,
        "tokens": len({o["pos"] for o in occ}),
        "episode_wall_ms": total_wall_ms,
        "tool_wait_ms": tool_wait_ms,
        "tool_wait_planned_ms": tool_wait_planned,
        "per_node": {str(k): v for k, v in sorted(per_node.items())},
        "shadow": {
            "calls": len(shadow),
            "total_ms": shadow_total_ms,
            "mean_ms": (shadow_total_ms / len(shadow)) if shadow else None,
            "per_node_mean_ms": shadow_per_node_mean,
            "layers_seen": sorted({s["layers"] for s in shadow}),
        },
        "occupancy": occ if len(occ) <= 20000 else occ[::max(1, len(occ) // 20000)],
        "episode_events": evs,
        "raw": {"root_log": str(root_path), "worker_logs": [str(out / f"w{i}.log")
                                                           for i in range(1, N_WORKERS + 1)]},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="3b", choices=sorted(MODELS))
    ap.add_argument("--scenarios", default="web_search,write,bash,code_review")
    ap.add_argument("--scenario-dir", default="/tmp/ev_feas/scenarios")
    # None = no shadow pass at all (pure occupancy measurement)
    # 0    = same
    # n>0  = run the bubble shadow over n layers and measure its cost
    # Share of the model given a redundant copy. Expressed as a fraction rather
    # than a layer count so the budget means the same thing at 28, 36 and 40
    # layers; a fixed count would be 64% of the 3B model and 40% of the 14B one.
    ap.add_argument("--shadow-fraction", default="0",
                    help="comma list of shares, e.g. 0.25,0.33. 0 = occupancy only")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    spec = MODELS[args.model]
    sdir = pathlib.Path(args.scenario_dir)
    outdir = pathlib.Path(args.out)
    fractions = [float(x) for x in args.shadow_fraction.split(",") if x.strip()]
    if not fractions:
        fractions = [0.0]

    results = []
    for name in [s.strip() for s in args.scenarios.split(",") if s.strip()]:
        scenario = sdir / f"{name}.scenario"
        if not scenario.exists():
            print(f"skip {name}: {scenario} missing", file=sys.stderr)
            continue
        for frac in fractions:
            tag = f"{args.model}_{name}_s{str(frac).replace('.', 'p')}"
            run_dir = outdir / tag
            rj = run_dir / "result.json"
            if rj.exists() and not args.force:
                print(f"[{tag}] already done", flush=True)
                results.append(json.loads(rj.read_text()))
                continue
            print(f"[{tag}] running (shadow_fraction={frac})", flush=True)
            r = run_one(args.model, spec, scenario, run_dir,
                        frac if frac > 0 else None, args.timeout)
            r["tag"] = tag
            (run_dir / "result.json").write_text(json.dumps(r, indent=2, ensure_ascii=False))
            results.append(r)
            _summarize(r)

    (outdir / f"summary_{args.model}.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nwrote {outdir / f'summary_{args.model}.json'}")
    return 0


def _summarize(r: dict) -> None:
    if r.get("error"):
        print(f"  ERROR {r['error']}", flush=True)
        return
    nodes = r.get("per_node") or {}
    if not nodes:
        print("  no occupancy data", flush=True)
        return
    tot_idle = sum(v["idle_avail"] for v in nodes.values())
    tot_strict = sum(v["idle_strict"] for v in nodes.values())
    sh = (r.get("shadow") or {}).get("mean_ms")
    print(f"  tokens={r['tokens']} wall={r['episode_wall_ms']/1000:.1f}s "
          f"tool_wait={r['tool_wait_ms']/1000:.2f}s", flush=True)
    for n, v in nodes.items():
        busy = 100 * v["exec"] / v["wall"] if v["wall"] else 0
        print(f"    node {n}: busy={busy:5.1f}%  idle_avail={v['idle_avail']/1000:7.2f}s "
              f"idle_strict={v['idle_strict']/1000:7.2f}s", flush=True)
    if sh:
        n_nodes = len(nodes)
        print(f"    shadow mean={sh:.2f} ms/call, calls={r['shadow']['calls']}, "
              f"total={r['shadow']['total_ms']/1000:.2f}s", flush=True)
        print(f"    idle_avail total={tot_idle/1000:.2f}s -> "
              f"idle/shadow={tot_idle/max(r['shadow']['total_ms'],1e-9):.2f}x", flush=True)
        print(f"    (idle+tool_wait)/shadow="
              f"{(tot_idle+r['tool_wait_ms'])/max(r['shadow']['total_ms'],1e-9):.2f}x", flush=True)


if __name__ == "__main__":
    sys.exit(main())
