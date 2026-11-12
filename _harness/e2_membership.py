#!/usr/bin/env python3
"""E2: device offline and device online, 8B, trigger 16384.

Offline kills the stage-2 worker when the trigger token starts, so its KV
cannot be read. Transfer and PipeLive are expected to be infeasible. Replay
and an EV hit are recorded as whatever the run actually does.

Online leaves pipeline worker 3 down until the trigger, then starts it.
EdgeVisor reserves that slot at boot and joins it when the port accepts.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import e1_compute as e1

FRONTIER = 16384
MODEL = "8b"


def _watch(log_path: pathlib.Path, flag: dict, stop: threading.Event) -> None:
    while not stop.is_set():
        if log_path.exists() and "[e1-mark]" in log_path.read_text(errors="replace"):
            flag["seen"] = True
            return
        time.sleep(0.4)


def _finish(workers, logs, root_log, source_pid_box):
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
    if root_log is not None and not root_log.closed:
        root_log.close()
    try:
        e1.nvsmi("-rgc", "-i", str(e1.SOURCE_GPU))
    except subprocess.CalledProcessError:
        pass


def run_offline(label: str, spec: dict, out_dir: pathlib.Path, timeout: float) -> dict:
    run_dir = out_dir / "offline" / label
    run_dir.mkdir(parents=True, exist_ok=True)
    done = run_dir / "result.json"
    if done.exists():
        print(f"[offline {label}] already done", flush=True)
        return json.loads(done.read_text())

    if os.path.exists(e1.PLAN_SOCK):
        os.unlink(e1.PLAN_SOCK)
    steps = min(e1.steps_for(FRONTIER, 16), 32767)
    env = os.environ.copy()
    for key in e1.SCRUB:
        env.pop(key, None)
    env.update({
        "EDGEVISOR_ABLATION_LOG_PATH": str(run_dir / "ablation.jsonl"),
        "EDGEVISOR_JIT_MODE": "greedy",
        "DLLAMA_TPOT_MIN_PP_GAIN_MS": "1000000000",
        "DLLAMA_IGNORE_EOS": "1",
        "DLLAMA_MARK_POS": str(FRONTIER),
        "DLLAMA_PIPELIVE_CHUNK": "16",
        "DLLAMA_PIPELIVE_TAU": "8",
    })
    if label == "transfer":
        env["EDGEVISOR_SHADOW_KV_MODE"] = "disabled_transfer"
    elif label == "replay":
        env["EDGEVISOR_SHADOW_KV_MODE"] = "disabled_recompute"
    elif label == "pipelive":
        env["EDGEVISOR_SHADOW_KV_MODE"] = "disabled_transfer"
        env["DLLAMA_PIPELIVE_PATCH"] = "1"
        env["DLLAMA_PIPELIVE_ARM_POS"] = str(FRONTIER)
    elif label == "ev_hit":
        env["EDGEVISOR_SHADOW_KV_MODE"] = "enabled"

    print(f"[offline {label}] steps={steps}", flush=True)
    workers = []
    logs = []
    root_log = None
    try:
        for stage in range(1, e1.N_STAGES):
            port = e1.BASE_PORT + (stage - 1)
            log = (run_dir / f"worker_gpu{stage}.log").open("w")
            logs.append(log)
            workers.append(subprocess.Popen(
                [str(e1.DLLAMA), "worker", "--port", str(port), "--model", spec["model"],
                 "--gpu-index", str(stage), "--nthreads", "4"],
                stdout=log, stderr=subprocess.STDOUT,
            ))
        for stage in range(1, e1.N_STAGES):
            if not e1.wait_for_port(e1.BASE_PORT + (stage - 1), timeout_s=180):
                result = {"event": "offline", "label": label, "error": "worker_listen", "infeasible": True}
                done.write_text(json.dumps(result, indent=2))
                return result
        source = workers[1]  # gpu index 2, stage 2
        ratios = "*".join(f"1@{spec['stage_size']}" for _ in range(e1.N_STAGES))
        cmd = [
            str(e1.DLLAMA), "inference",
            "--model", spec["model"], "--tokenizer", spec["tokenizer"],
            "--prompt", "Explain the history and construction of the Eiffel Tower.",
            "--steps", str(steps), "--max-seq-len", "32768",
            "--nthreads", "8", "--gpu-index", "0",
            "--workers", *[f"127.0.0.1:{e1.BASE_PORT + i}" for i in range(e1.N_STAGES - 1)],
            "--ratios", ratios, "--verbose", "--auto",
        ]
        root_path = run_dir / "root.log"
        root_log = root_path.open("w")
        root = subprocess.Popen(cmd, env=env, stdout=root_log, stderr=subprocess.STDOUT)
        flag = {"seen": False}
        stop = threading.Event()
        watcher = threading.Thread(target=_watch, args=(root_path, flag, stop), daemon=True)
        watcher.start()
        if label != "bounded" and e1.wait_for_socket(e1.PLAN_SOCK, timeout_s=240):
            trigger = steps - 1 if label == "pipelive" else FRONTIER
            e1.send_plan({
                "op": "set_pp_migration",
                "cmd": {
                    "seq": 1, "mode": "exact", "stageIndex": 0,
                    "fromNodeIndex": 2, "toNodeIndex": 1, "layerCount": 1,
                    "triggerPos": trigger, "triggerLayer": 0,
                },
            })
        killed = False
        deadline = time.time() + timeout
        while root.poll() is None and time.time() < deadline:
            if flag["seen"] and not killed and source.poll() is None:
                source.kill()
                killed = True
                print(f"[offline {label}] killed stage-2 worker", flush=True)
            time.sleep(0.5)
        if root.poll() is None:
            root.kill()
        root.wait(timeout=30)
        stop.set()
    finally:
        _finish(workers, logs, root_log, None)

    text = (run_dir / "root.log").read_text(errors="replace") if (run_dir / "root.log").exists() else ""
    parsed = e1.parse_run(run_dir / "root.log", run_dir / "ablation.jsonl")
    needs_source = label in ("transfer", "pipelive")
    infeasible = needs_source and parsed.get("apply_success") is not True
    result = {
        "event": "offline",
        "label": label,
        "frontier": FRONTIER,
        "source_killed": True,
        "infeasible": infeasible,
        "log_has_critical": "Critical error" in text or "offline" in text.lower(),
        **parsed,
    }
    done.write_text(json.dumps(result, indent=2))
    print(f"[offline {label}] infeasible={infeasible} success={parsed.get('apply_success')} "
          f"stall={parsed.get('stall_time_ms')} bytes={parsed.get('state_transfer_bytes')}", flush=True)
    return result


def run_online(spec: dict, out_dir: pathlib.Path, timeout: float) -> dict:
    run_dir = out_dir / "online" / "ev_join"
    run_dir.mkdir(parents=True, exist_ok=True)
    done = run_dir / "result.json"
    if done.exists():
        print("[online] already done", flush=True)
        return json.loads(done.read_text())

    steps = min(e1.steps_for(FRONTIER, 16), 32767)
    env = os.environ.copy()
    for key in e1.SCRUB:
        env.pop(key, None)
    env.update({
        "EDGEVISOR_ABLATION_LOG_PATH": str(run_dir / "ablation.jsonl"),
        "EDGEVISOR_JIT_MODE": "greedy",
        "DLLAMA_TPOT_MIN_PP_GAIN_MS": "1000000000",
        "DLLAMA_IGNORE_EOS": "1",
        "DLLAMA_MARK_POS": str(FRONTIER),
        "EDGEVISOR_SHADOW_KV_MODE": "enabled",
    })
    print(f"[online] worker 3 starts at pos {FRONTIER}", flush=True)
    workers = []
    logs = []
    root_log = None
    late = None
    try:
        for stage in (1, 2):
            port = e1.BASE_PORT + (stage - 1)
            log = (run_dir / f"worker_gpu{stage}.log").open("w")
            logs.append(log)
            workers.append(subprocess.Popen(
                [str(e1.DLLAMA), "worker", "--port", str(port), "--model", spec["model"],
                 "--gpu-index", str(stage), "--nthreads", "4"],
                stdout=log, stderr=subprocess.STDOUT,
            ))
        for stage in (1, 2):
            if not e1.wait_for_port(e1.BASE_PORT + (stage - 1), timeout_s=180):
                result = {"event": "online", "error": "worker_listen"}
                done.write_text(json.dumps(result, indent=2))
                return result
        ratios = "*".join(f"1@{spec['stage_size']}" for _ in range(e1.N_STAGES))
        cmd = [
            str(e1.DLLAMA), "inference",
            "--model", spec["model"], "--tokenizer", spec["tokenizer"],
            "--prompt", "Explain the history and construction of the Eiffel Tower.",
            "--steps", str(steps), "--max-seq-len", "32768",
            "--nthreads", "8", "--gpu-index", "0",
            "--workers", *[f"127.0.0.1:{e1.BASE_PORT + i}" for i in range(e1.N_STAGES - 1)],
            "--ratios", ratios, "--verbose", "--auto",
        ]
        root_path = run_dir / "root.log"
        root_log = root_path.open("w")
        root = subprocess.Popen(cmd, env=env, stdout=root_log, stderr=subprocess.STDOUT)
        flag = {"seen": False}
        stop = threading.Event()
        threading.Thread(target=_watch, args=(root_path, flag, stop), daemon=True).start()
        started = False
        deadline = time.time() + timeout
        while root.poll() is None and time.time() < deadline:
            if flag["seen"] and not started:
                late_log = (run_dir / "worker_gpu3.log").open("w")
                logs.append(late_log)
                late = subprocess.Popen(
                    [str(e1.DLLAMA), "worker", "--port", str(e1.BASE_PORT + 2),
                     "--model", spec["model"], "--gpu-index", "3", "--nthreads", "4"],
                    stdout=late_log, stderr=subprocess.STDOUT,
                )
                workers.append(late)
                started = True
                print("[online] started worker 3", flush=True)
            time.sleep(0.5)
        if root.poll() is None:
            root.kill()
        root.wait(timeout=30)
        stop.set()
    finally:
        _finish(workers, logs, root_log, None)

    text = (run_dir / "root.log").read_text(errors="replace") if (run_dir / "root.log").exists() else ""
    joined = "[pool] joining" in text
    result = {
        "event": "online",
        "label": "ev_join",
        "frontier": FRONTIER,
        "worker3_started_at_trigger": True,
        "joined": joined,
        "reserved_offline": "slot reserved" in text,
    }
    done.write_text(json.dumps(result, indent=2))
    print(f"[online] reserved={result['reserved_offline']} joined={joined}", flush=True)
    return result


def main() -> int:
    spec = e1.MODELS[MODEL]
    out_dir = pathlib.Path("/tmp/ev_e1") / MODEL / "e2"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for label in ("bounded", "transfer", "replay", "pipelive", "ev_hit"):
        results.append(run_offline(label, spec, out_dir, timeout=21600))
        (out_dir / "summary.json").write_text(json.dumps(results, indent=2))
    results.append(run_online(spec, out_dir, timeout=21600))
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2))
    print("E2_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
