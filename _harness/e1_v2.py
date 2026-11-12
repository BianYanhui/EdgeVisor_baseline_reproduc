#!/usr/bin/env python3
"""E1 v2: repeated degradation inside one episode, with weight cost charged.

What changed from the first pass (whose numbers were discarded):

  * Weight residency is now explicit. `EDGEVISOR_WEIGHT_RESIDENCY=preallocated`
    is EV: it holds the layer's weights before the fault. Everything else is
    `on_demand`, so the receiver streams the layer from the model file inside
    the migration and that time lands in `stall_time_ms`.

  * A degradation schedule replaces the single one-shot slowdown. Several
    windows can fire in one episode, each with its own severity, so recovery is
    measured on a pipeline that degrades, recovers, and degrades again.

  * Each fault event carries its own migration. A move can span more than one
    layer, and a second move in the same episode resolves to the next layer the
    source still owns.

Arms
----
bounded     no move; run the episode out on the degraded stage
transfer    full KV copy at the trigger
replay      no copy; recompute history on the receiver
pipelive    patch the residual during decode, switch at the trigger
ev_hit      pre-reserved state and weights; the trigger only switches
ev_miss     route not in the reserved set; falls back to a full copy

Metrics per fault event: trigger position, time from trigger to the first
token on the new route, stall inside the migration, KV bytes, recompute units,
weight bytes uploaded, and whether the move applied.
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

DLLAMA = pathlib.Path("/home/byh/B01/EdgeVisor-wansongcc/EdgeVisor/dllama")
PLAN_SOCK = "/tmp/dllama_plan.sock"
BASE_PORT = 9992
N_STAGES = 4
SOURCE_GPU = 2
TARGET_GPU = 1

MODELS = {
    "3b": {
        "model": "/home/byh/B01/models/llama3.2_3b_instruct_q40/dllama_model_llama3.2-3b-instruct_q40.m",
        "tokenizer": "/home/byh/B01/models/llama3.1_instruct_q40/dllama_tokenizer_llama_3_1.t",
        "stage_size": 7,
        "n_layers": 28,
        "kv_dim": 1024,
        # (stage_size - k) * slowdown == stage_size + k  =>  k = stage_size *
        # (slowdown-1)/(slowdown+1). Rounded up, so the target does not become
        # the new bottleneck by a wide margin.
        "rebalance_layers": {"4": 4, "6": 5},
    },
    "8b": {
        "model": "/home/byh/B01/models/qwen3_8b_q40/dllama_model_qwen3_8b_q40.m",
        "tokenizer": "/home/byh/B01/models/qwen3_8b_q40/dllama_tokenizer_qwen3_8b.t",
        "stage_size": 9,
        "n_layers": 36,
        "kv_dim": 1024,
        "rebalance_layers": {"4": 6, "6": 7},
    },
    "14b": {
        "model": "/home/byh/B01/models/qwen3_14b_q40/dllama_model_qwen3_14b_q40.m",
        "tokenizer": "/home/byh/B01/models/qwen3_14b_q40/dllama_tokenizer_qwen3_14b.t",
        "stage_size": 10,
        "n_layers": 40,
        "kv_dim": 1024,
        "rebalance_layers": {"4": 6, "6": 8},
    },
}

# Every knob the arms set has to be cleared first: an exported variable in the
# parent shell silently turns a control run into a treatment run.
SCRUB = (
    "DLLAMA_BACKGROUND_PRECOPY",
    "DLLAMA_BACKGROUND_PRECOPY_MAX_PASSES",
    "DLLAMA_PIPELIVE_PATCH",
    "DLLAMA_PIPELIVE_ARM_POS",
    "DLLAMA_PIPELIVE_CHUNK",
    "DLLAMA_PIPELIVE_TAU",
    "DLLAMA_EPISODE_SCRIPT",
    "DLLAMA_TPOT_MIN_PP_GAIN_MS",
    "EDGEVISOR_JIT_MODE",
    "EDGEVISOR_ABLATION_LOG_PATH",
    "EDGEVISOR_SHADOW_KV_MODE",
    "EDGEVISOR_WEIGHT_RESIDENCY",
    "DLLAMA_IGNORE_EOS",
    "DLLAMA_MARK_POS",
    "DLLAMA_FAULT_SCHEDULE",
    "DLLAMA_FAULT_SCHEDULE_CALIBRATE",
    # Must not leak into worker environments: the root decides redundant
    # segments via CLI and broadcasts the decision.
    "DLLAMA_RUNTIME_REDUNDANT_SEG_ENABLED",
    "DLLAMA_RUNTIME_ACTIVE_SEG_ENABLED",
    "DLLAMA_RUNTIME_REDUNDANT_BOUNDARY_LAYERS",
    "DLLAMA_BUBBLE_SHADOW_KV",
    "DLLAMA_BUBBLE_SHADOW_KV_LOG",
    "DLLAMA_BUBBLE_SHADOW_KV_DURING_FORWARD",
    "DLLAMA_REDUNDANT_BOUNDARY_BUDGET",
    "DLLAMA_REDUNDANT_BOUNDARY_DEPTH",
    "DLLAMA_SCENARIO_PROBABILITIES",
    "DLLAMA_COVERAGE_POLICY",
    "DLLAMA_FAULT_STEP_COST_US",
    "DLLAMA_MIGRATION_LAYER_LIST",
)

ARMS = ("bounded", "transfer", "replay", "pipelive", "ev_hit", "ev_miss")


def wait_for_port(port: int, timeout_s: float = 180.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.4)
    return False


def wait_for_socket(path: str, timeout_s: float = 240.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if os.path.exists(path):
            return True
        time.sleep(0.2)
    return False


def send_plan(req: dict, timeout_s: float = 10.0) -> dict:
    if not os.path.exists(PLAN_SOCK):
        return {"ok": False, "reason": "plan socket absent"}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout_s)
        s.connect(PLAN_SOCK)
        s.sendall((json.dumps(req) + "\n").encode())
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(8192)
            if not chunk:
                break
            buf += chunk
    text = buf.decode(errors="replace").strip()
    try:
        return json.loads(text.splitlines()[0])
    except (json.JSONDecodeError, IndexError):
        return {"raw": text}


def fault_schedule_spec(faults: list[dict], max_seq_len: int) -> str:
    """Build the dllama fault schedule.

    A fault marked `persist` runs to the end of the sequence: a stage that lost
    capacity stays lost, which is the case where rebalancing the pipeline can
    actually pay back. A bounded window tests only the recovery cost.
    """
    parts = []
    for f in faults:
        end = max_seq_len - 1 if f.get("persist") else f["pos_end"]
        parts.append(f"{SOURCE_GPU}:{f['pos_begin']}-{end}:{f['slowdown']}")
    return ",".join(parts)


def layers_for_fault(fault: dict, spec: dict, args) -> int:
    """Layers to move for this fault.

    Rebalancing asks for enough layers that the degraded stage stops being the
    bottleneck; anything less moves cost without recovering throughput. An
    explicit `layers` on the fault, or --layers, overrides the heuristic.
    """
    if "layers" in fault:
        return fault["layers"]
    if args.layers is not None:
        return args.layers
    if fault.get("rebalance"):
        return spec["rebalance_layers"].get(str(int(fault["slowdown"])), 1)
    return 1


def steps_for(faults: list[dict], tail: int) -> int:
    end = max(f["pos_end"] for f in faults)
    return end + tail


def arm_env(arm: str, spec: dict, args, ablation: pathlib.Path, steps: int) -> dict:
    env = os.environ.copy()
    for key in SCRUB:
        env.pop(key, None)
    env.update({
        "EDGEVISOR_ABLATION_LOG_PATH": str(ablation),
        "EDGEVISOR_JIT_MODE": "greedy",
        "DLLAMA_TPOT_MIN_PP_GAIN_MS": "1000000000",
        "DLLAMA_IGNORE_EOS": "1",
        "DLLAMA_MIGRATION_VERBOSE_LOG": "1",
        "DLLAMA_FAULT_SCHEDULE": fault_schedule_spec(args.faults, steps),
        # One anchor per fault so the harness can time each recovery from its
        # own trigger, and per-token times to find the first token after it.
        "DLLAMA_MARK_POS": ",".join(str(f["pos_begin"]) for f in args.faults),
    })
    if arm == "transfer":
        env["EDGEVISOR_SHADOW_KV_MODE"] = "disabled_transfer"
        env["EDGEVISOR_WEIGHT_RESIDENCY"] = "on_demand"
    elif arm == "replay":
        env["EDGEVISOR_SHADOW_KV_MODE"] = "disabled_recompute"
        env["EDGEVISOR_WEIGHT_RESIDENCY"] = "on_demand"
    elif arm == "pipelive":
        env["EDGEVISOR_SHADOW_KV_MODE"] = "disabled_transfer"
        env["EDGEVISOR_WEIGHT_RESIDENCY"] = "on_demand"
        env["DLLAMA_PIPELIVE_PATCH"] = "1"
        env["DLLAMA_PIPELIVE_CHUNK"] = str(args.chunk)
        env["DLLAMA_PIPELIVE_TAU"] = str(args.tau)
        env["DLLAMA_PIPELIVE_ARM_POS"] = str(args.faults[0]["pos_begin"])
    elif arm == "ev_hit":
        # EV's reservation is prepared in spare time, not on the token's
        # critical path. `DLLAMA_BUBBLE_SHADOW_KV` is the path that does that:
        # it runs the reserved segments after the forward, under its own budget,
        # instead of splicing them into the forward graph the way
        # --runtime-redundant-seg-enabled does. The inline variant costs about
        # 20 ms per token; the bubble variant's work lands in idle time.
        #
        # It requires a single executor thread. On this PP topology that is not
        # a penalty: one stage per node means the extra threads only add
        # synchronisation, and the single-thread run is measurably faster. Every
        # arm runs single-threaded so the comparison stays like-for-like.
        env["EDGEVISOR_SHADOW_KV_MODE"] = "enabled"
        env["EDGEVISOR_WEIGHT_RESIDENCY"] = "preallocated"
        env["DLLAMA_BUBBLE_SHADOW_KV"] = "1"
        env["DLLAMA_BUBBLE_SHADOW_KV_LOG"] = "1"
        env["DLLAMA_BUBBLE_SHADOW_KV_DURING_FORWARD"] = "1"
        env["DLLAMA_REDUNDANT_BOUNDARY_BUDGET"] = str(args.ev_budget_boundaries)
        env["DLLAMA_REDUNDANT_BOUNDARY_DEPTH"] = str(args.ev_depth_layers)
        env["DLLAMA_RUNTIME_REDUNDANT_BOUNDARY_LAYERS"] = str(args.ev_depth_layers)
        env["DLLAMA_SCENARIO_PROBABILITIES"] = args.ev_boundary_prior
    elif arm == "ev_miss":
        # The prediction was wrong: the fault lands on a boundary EV did not
        # reserve, so it pays a full copy like any reactive arm.
        #
        # The graph still has to provision the boundary, otherwise the move is
        # rejected outright ("target stage lacks provisioned layer") and the arm
        # measures a failed command instead of a degraded-but-working recovery.
        # Provisioning is a boot-time structural property; what EV's prediction
        # decides is whether the state is actually kept warm. So the boundary is
        # built but its redundant segments stay disabled, and the prior points
        # somewhere else to reflect the misprediction.
        env["EDGEVISOR_SHADOW_KV_MODE"] = "disabled_transfer"
        env["EDGEVISOR_WEIGHT_RESIDENCY"] = "on_demand"
        env["DLLAMA_REDUNDANT_BOUNDARY_BUDGET"] = str(args.ev_boundary_count)
        env["DLLAMA_REDUNDANT_BOUNDARY_DEPTH"] = str(args.ev_depth_layers)
        env["DLLAMA_RUNTIME_REDUNDANT_BOUNDARY_LAYERS"] = str(args.ev_depth_layers)
        env["DLLAMA_SCENARIO_PROBABILITIES"] = args.ev_boundary_prior_miss
    elif arm == "bounded":
        env["EDGEVISOR_SHADOW_KV_MODE"] = "disabled_transfer"
        env["EDGEVISOR_WEIGHT_RESIDENCY"] = "preallocated"
    else:
        raise ValueError(arm)
    env["DLLAMA_FAULT_SCHEDULE_CALIBRATE"] = "1"
    return env


def arm_cli_flags(arm: str) -> list[str]:
    """Root-only flags for an arm.

    Redundant segments are a graph property the root decides and broadcasts, so
    the switch has to be a CLI flag rather than an env var the worker reads.
    """
    if arm == "ev_hit":
        return ["--runtime-redundant-seg-enabled"]
    return []

def collect_events(ablation: pathlib.Path) -> list[dict]:
    events = []
    if not ablation.exists():
        return events
    for line in ablation.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("event_id") == "pp_migration_recover":
            events.append(ev)
    return events


def parse_weight_loads(log_path: pathlib.Path) -> list[dict]:
    out = []
    if not log_path.exists():
        return out
    for line in log_path.read_text(errors="replace").splitlines():
        m = re.search(r"\[weight-load\] node=(\d+) layers=(\d+) bytes=(\d+) elapsed_ms=([0-9.]+)", line)
        if m:
            out.append({
                "node": int(m.group(1)),
                "layers": int(m.group(2)),
                "bytes": int(m.group(3)),
                "elapsed_ms": float(m.group(4)),
            })
    return out


def run_arm(arm: str, spec: dict, args, out_dir: pathlib.Path) -> dict:
    run_dir = out_dir / arm
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "result.json").exists() and not args.force:
        print(f"[{arm}] already done", flush=True)
        return json.loads((run_dir / "result.json").read_text())

    ablation = run_dir / "ablation.jsonl"
    if ablation.exists():
        ablation.unlink()
    if os.path.exists(PLAN_SOCK):
        os.unlink(PLAN_SOCK)

    steps = min(steps_for(args.faults, args.tail_tokens), args.max_seq_len - 1)
    env = arm_env(arm, spec, args, ablation, steps)
    ratios = "*".join(f"1@{spec['stage_size']}" for _ in range(N_STAGES))

    print(f"[{arm}] steps={steps} schedule={env['DLLAMA_FAULT_SCHEDULE']}", flush=True)
    workers, logs = [], []
    root_log_path = run_dir / "root.log"
    root_log = root_log_path.open("w")
    try:
        for stage in range(1, N_STAGES):
            log = (run_dir / f"worker_gpu{stage}.log").open("w")
            logs.append(log)
            workers.append(subprocess.Popen(
                [str(DLLAMA), "worker", "--port", str(BASE_PORT + stage - 1),
                 "--model", spec["model"], "--gpu-index", str(stage),
                 "--nthreads", str(args.threads)],
                stdout=log, stderr=subprocess.STDOUT, env=env,
            ))
        for stage in range(1, N_STAGES):
            if not wait_for_port(BASE_PORT + stage - 1):
                return {"arm": arm, "error": "worker_listen"}

        cmd = [
            str(DLLAMA), "inference",
            "--model", spec["model"], "--tokenizer", spec["tokenizer"],
            "--prompt", args.prompt, "--steps", str(steps),
            "--max-seq-len", str(args.max_seq_len), "--nthreads", str(args.threads),
            "--gpu-index", "0",
            "--workers", *[f"127.0.0.1:{BASE_PORT + i}" for i in range(N_STAGES - 1)],
            "--ratios", ratios, "--verbose", "--auto",
            *arm_cli_flags(arm),
        ]
        root = subprocess.Popen(cmd, env=env, stdout=root_log, stderr=subprocess.STDOUT)
        injections = []

        # Issue one migration per fault, waiting for the previous one to land:
        # the plan cache holds a single command, and the ownership-aware
        # resolver needs the previous move applied before it can pick the next
        # still-owned layer.
        if arm != "bounded":
            if wait_for_socket(PLAN_SOCK, timeout_s=180):
                for index, fault in enumerate(args.faults):
                    trigger = fault["pos_begin"]
                    req = {
                        "op": "set_pp_migration",
                        "cmd": {
                            "seq": index + 1,
                            "mode": "exact",
                            "stageIndex": 0,
                            "fromNodeIndex": SOURCE_GPU,
                            "toNodeIndex": TARGET_GPU,
                            "layerCount": layers_for_fault(fault, spec, args),
                            "triggerPos": trigger,
                            "triggerLayer": 0,
                        },
                    }
                    resp = send_plan(req)
                    injections.append({"trigger_pos": trigger, "response": resp})
                    print(f"[{arm}] inject pos={trigger} -> {str(resp)[:160]}", flush=True)
                    if index + 1 < len(args.faults):
                        # Let this one apply before queueing the next.
                        deadline = time.time() + args.inter_fault_wait
                        target = index + 1
                        while time.time() < deadline:
                            if len(collect_events(ablation)) >= target:
                                break
                            time.sleep(0.5)
            else:
                print(f"[{arm}] plan socket never appeared", file=sys.stderr, flush=True)

        try:
            root.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            print(f"[{arm}] root timeout", file=sys.stderr, flush=True)
            root.kill()
    finally:
        root_log.close()
        for w in workers:
            if w.poll() is None:
                w.terminate()
        for w in workers:
            try:
                w.wait(timeout=15)
            except subprocess.TimeoutExpired:
                w.kill()
        for log in logs:
            log.close()

    events = collect_events(ablation)
    weight_loads = parse_weight_loads(run_dir / "worker_gpu1.log")
    text = root_log_path.read_text(errors="replace")
    token_times = [(int(m.group(1)), int(m.group(2)))
                   for m in re.finditer(r"\[e1-token\] pos=(\d+) t_mono_ns=(\d+)", text)]
    # Health checks that would otherwise only surface as a suspiciously good
    # number weeks later. Each one is a property the arm claims to have.
    # Redundant segments live in the worker that owns the boundary, not in the
    # root, so the reservation check has to look at every process log.
    all_logs = text
    for extra in sorted(run_dir.glob("worker_gpu*.log")):
        all_logs += "\n" + extra.read_text(errors="replace")
    checks = {}
    if arm == "ev_hit":
        # EV's reservation is filled by the bubble path, so that is what has to
        # be present. Counting enabled redundant segments would be wrong here:
        # in this path those segments are deliberately kept out of the forward
        # graph and driven from the bubble instead.
        bubble_calls = len(re.findall(r"\[bubble-shadow-kv\]", all_logs))
        completed = len(re.findall(r"\[bubble-shadow-kv\].*completed=1", all_logs))
        checks["bubble_shadow_calls"] = bubble_calls
        checks["bubble_shadow_completed"] = completed
        checks["reservation_is_real"] = bubble_calls > 0 and completed > 0
        # It must also stay bounded: a reservation that grew to every boundary
        # would be covering work EV never predicted, and the sweep would have
        # nothing to sweep.
        total_plan = re.search(r"runtime plan: layers=(\d+) stages=(\d+) active=(\d+) redundant=(\d+)", text)
        if total_plan:
            redundant_marks = int(total_plan.group(4))
            checks["redundant_marks"] = redundant_marks
            checks["reservation_is_budgeted"] = 0 < redundant_marks < 24
        # And the switch must use the prepared state, not fall back to a copy.
        routes = [e.get("fallback_reason") for e in events]
        checks["took_precomputed_state"] = bool(routes) and all(
            r == "shadow_kv_precomputed_redundant_state" for r in routes)
        checks["transferred_no_kv"] = all(
            (e.get("state_transfer_bytes") or 0) == 0 for e in events)
    if arm != "bounded":
        checks["all_moves_applied"] = bool(events) and all(
            e.get("apply_success") is True for e in events)
        checks["one_event_per_fault"] = len(events) == len(args.faults)
    checks["tokens_generated"] = bool(re.search(r"Prediction \(root wall-clock\)", text))
    failed = [k for k, v in checks.items() if v is False]
    if failed:
        print(f"[{arm}] SELF-CHECK FAILED: {failed}", file=sys.stderr, flush=True)

    # Decode rate before the fault. EV's reservation is prepared by the bubble
    # path, so its cost shows up here only if it displaced useful work; the
    # bubble's own elapsed time is reported separately as `bubble_*`.
    prefault_tps = None
    if token_times and args.faults:
        cut = min(f["pos_begin"] for f in args.faults)
        pre = [(p, t) for p, t in token_times if p < cut]
        if len(pre) > 8:
            span = (pre[-1][1] - pre[0][1]) / 1e9
            if span > 0:
                prefault_tps = round((len(pre) - 1) / span, 3)
    marks = [(int(m.group(1)), int(m.group(2)))
             for m in re.finditer(r"\[e1-mark\] pos=(\d+) t_mono_ns=(\d+)", text)]
    tok = re.findall(r"Prediction \(root wall-clock\)\s+nTokens: (\d+)\s+tokens/s:\s*([0-9.]+)", text)
    end = re.search(r"\[e1-end\] pos=(\d+) t_mono_ns=(\d+)", text)

    def first_token_after(ns: int):
        """Wall time to the first token produced at or after this instant."""
        for pos, t in token_times:
            if t >= ns:
                return pos, t
        return None, None

    # Per fault: trigger position, and (for arms that actually move) the time
    # from that trigger to the switch. `stall_time_ms` is the migration window
    # itself and already contains the weight upload.
    per_fault = []
    for index, fault in enumerate(args.faults):
        ev = events[index] if index < len(events) else None
        wl = weight_loads[index] if index < len(weight_loads) else None
        trigger = fault["pos_begin"]
        mark_ns = None
        for mpos, mns in marks:
            if mpos == trigger:
                mark_ns = mns
                break
        entry = {
            "fault_index": index,
            "trigger_pos": trigger,
            "pos_end": fault["pos_end"],
            "slowdown": fault["slowdown"],
            "persist": fault.get("persist", False),
            "layers_requested": layers_for_fault(fault, spec, args),
        }
        if ev is not None:
            # Time from the trigger to the moment the migration completed. For
            # EV hit this is just the switch; for a reactive arm it includes the
            # weight upload and the KV move.
            ev_ns = ev.get("t_mono_ns")
            if mark_ns is not None and isinstance(ev_ns, (int, float)):
                entry["trigger_to_complete_ms"] = (float(ev_ns) - float(mark_ns)) / 1e6
            entry.update({
                "trigger_pos_logged": ev.get("trigger_pos"),
                "stall_ms": ev.get("stall_time_ms"),
                "kv_bytes": ev.get("state_transfer_bytes"),
                "recompute_units": ev.get("recompute_tokens_or_layers"),
                "apply_success": ev.get("apply_success"),
                "route": ev.get("fallback_reason"),
            })
        # Main metric: trigger -> first token emitted on the new route. Anchored
        # on the event timestamp when there is one, else on the mark itself.
        anchor_ns = ev.get("t_mono_ns") if ev is not None else None
        if not isinstance(anchor_ns, (int, float)):
            anchor_ns = mark_ns
        if isinstance(anchor_ns, (int, float)):
            pos_after, t_after = first_token_after(int(anchor_ns))
            entry["first_token_pos"] = pos_after
            # From the trigger, not from the event: the reader cares how long
            # the request was stalled, which starts when the fault hit.
            if mark_ns is not None and t_after is not None:
                entry["trigger_to_first_token_ms"] = (t_after - mark_ns) / 1e6
            if t_after is not None:
                entry["complete_to_first_token_ms"] = (t_after - int(anchor_ns)) / 1e6
        if wl is not None:
            entry.update({
                "weight_load_ms": wl["elapsed_ms"],
                "weight_load_bytes": wl["bytes"],
                "weight_load_layers": wl["layers"],
            })
        else:
            entry.update({"weight_load_ms": 0.0, "weight_load_bytes": 0, "weight_load_layers": 0})
        per_fault.append(entry)

    episode_ms = None
    if marks and end:
        episode_ms = (int(end.group(2)) - marks[0][1]) / 1e6

    # Bubble shadow accounting: how much preparation work EV actually did, and
    # how much of the token's wall time it occupied. `budget_hit` would mean the
    # bubble could not finish a pass inside its slice.
    bubble_us = [int(m.group(1)) for m in re.finditer(r"\[bubble-shadow-kv\].*elapsed_us=(\d+)", all_logs)]
    bubble_ops = [int(m.group(1)) for m in re.finditer(r"\[bubble-shadow-kv\].*ops=(\d+)", all_logs)]
    bubble_stats = {
        "calls": len(bubble_us),
        "total_ms": round(sum(bubble_us) / 1000.0, 1) if bubble_us else 0.0,
        "mean_ms": round(sum(bubble_us) / len(bubble_us) / 1000.0, 2) if bubble_us else 0.0,
        "mean_ops": round(sum(bubble_ops) / len(bubble_ops), 1) if bubble_ops else 0.0,
    }

    result = {
        "arm": arm,
        "model": args.model_key,
        "threads": args.threads,
        "steps": steps,
        "faults": per_fault,
        "episode_from_first_trigger_ms": episode_ms,
        # Wall time for the whole run, and the decode rate before the fault.
        # EV's reservation costs compute before the fault, so its pre-fault
        # throughput is what pays for the fast switch; both numbers are needed
        # to say whether the trade is worth it.
        "tokens_per_s": float(tok[-1][1]) if tok else None,
        "pred_tokens": int(tok[-1][0]) if tok else None,
        "prefault_tokens_per_s": prefault_tps,
        "self_checks": checks,
        "self_check_failed": failed,
        "bubble_shadow": bubble_stats,
        "events": events,
        "injections": injections,
        "weight_loads": weight_loads,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    moved = sum(1 for f in per_fault if f.get("apply_success"))
    print(f"[{arm}] faults={len(per_fault)} moved={moved} tok/s={result['tokens_per_s']}", flush=True)
    for f in per_fault:
        print(f"    pos={f['trigger_pos']:>6} stall={f.get('stall_ms')} "
              f"weight_ms={f['weight_load_ms']} kv_bytes={f.get('kv_bytes')}", flush=True)
    return result


def parse_faults(text: str) -> list[dict]:
    """Parse "pos_begin-pos_end:slowdown[:layers][@flags]".

    Flags: `persist` runs the fault to the end of the sequence, `rebalance`
    picks the layer count that restores pipeline balance for this slowdown.
    """
    faults = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        flags = set()
        if "@" in item:
            item, flag_text = item.split("@", 1)
            flags = {f.strip() for f in flag_text.split("+") if f.strip()}
        parts = item.split(":")
        window = parts[0]
        slowdown = float(parts[1])
        layers = int(parts[2]) if len(parts) > 2 and parts[2] else None
        begin, end = window.split("-")
        entry = {
            "pos_begin": int(begin),
            "pos_end": int(end),
            "slowdown": slowdown,
            "persist": "persist" in flags,
            "rebalance": "rebalance" in flags,
        }
        if layers is not None:
            entry["layers"] = layers
        faults.append(entry)
    return faults


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", default="8b", choices=sorted(MODELS))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--faults", default="1024-1400:4,2600-3000:6",
                    help="pos_begin-pos_end:slowdown[:layers], comma separated")
    ap.add_argument("--layers", type=int, default=None,
                    help="layers per move; omit to use the rebalance heuristic "
                         "(stage_size*(s-1)/(s+1) for a fault tagged @rebalance)")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--tau", type=int, default=8)
    ap.add_argument("--tail-tokens", type=int, default=256)
    ap.add_argument("--max-seq-len", type=int, default=32768)
    ap.add_argument("--prompt", default="Explain the history and construction of the Eiffel Tower.")
    ap.add_argument("--timeout", type=float, default=7200.0)
    ap.add_argument("--inter-fault-wait", type=float, default=600.0)
    # EV's reservation budget. This is the whole point of EV: cover the boundary
    # most likely to fail, not every boundary. ev_budget_boundaries is how many
    # boundaries get shadow state, ev_depth_layers how many layers deep each one
    # goes. Both feed the hit-rate sweep later; the matrix uses a fixed pair so
    # ev_hit and ev_miss are compared at equal cost.
    ap.add_argument("--threads", type=int, default=1,
                    help="executor threads. One stage per node here, so extra "
                         "threads only add sync cost; 1 is also what the bubble "
                         "shadow path requires")
    ap.add_argument("--ev-budget-boundaries", type=int, default=1)
    ap.add_argument("--ev-depth-layers", type=int, default=0,
                    help="0 = the model's own rebalance layer count")
    # Which PP boundary the degradation actually lands on, as a boundary index.
    # Our fault moves stage 2 -> 1, which is boundary 1 of a 4-stage chain. EV's
    # prior must point here for a hit to be possible at all.
    ap.add_argument("--ev-fault-boundary", type=int, default=1)
    ap.add_argument("--ev-boundary-count", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.faults = parse_faults(args.faults)
    if not args.faults:
        print("no faults parsed", file=sys.stderr)
        return 2
    spec = MODELS[args.model_key]
    # EV must reserve enough for the move it may have to serve, otherwise a hit
    # is impossible by construction and the arm measures nothing. Default the
    # depth to the rebalance layer count of the first fault.
    if args.ev_depth_layers <= 0:
        args.ev_depth_layers = layers_for_fault(args.faults[0], spec, args)
    # Prior text for each arm. Hit concentrates the prior on the boundary that
    # actually degrades; miss puts it on a different one, so the pair differs
    # only in whether EV's prediction was correct.
    def prior_text(target: int, count: int) -> str:
        probs = [0.0] * max(count, 1)
        if 0 <= target < len(probs):
            probs[target] = 1.0
        return ",".join(f"{p:.2f}" for p in probs)
    args.ev_boundary_prior = prior_text(args.ev_fault_boundary, args.ev_boundary_count)
    miss_target = 0 if args.ev_fault_boundary != 0 else 1
    args.ev_boundary_prior_miss = prior_text(miss_target, args.ev_boundary_count)
    out_dir = pathlib.Path(args.out) / args.model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    results = []
    for arm in arms:
        results.append(run_arm(arm, spec, args, out_dir))
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nwrote {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
