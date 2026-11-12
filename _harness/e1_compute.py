#!/usr/bin/env python3
"""E1: compute slowdown, source KV still readable, EV always a hit.

Context is 32K. Triggers are 1024, 2048, 4096, 8192, 16384 unless overridden.
The source stage is GPU 2 (pipeline stage 2). Its SM clock is locked to
600 MHz for the run and restored afterwards. Clock control needs a privileged
container because the host user cannot change clocks directly.

Route is stage 2 -> stage 1, one layer. On this substrate that is the
precomputed-shadow direction, so EDGEVISOR_SHADOW_KV_MODE=enabled switches
without a copy. disabled_transfer is the full copy. PipeLive stays idle until
the trigger, then patches, and pulls the switch forward once the residual is
within tau.

Arms: bounded, transfer, replay, pipelive, ev_hit.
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
CLAMP_MHZ = 600
SOURCE_GPU = 2

MODELS = {
    "3b": {
        "model": "/home/byh/B01/models/llama3.2_3b_instruct_q40/dllama_model_llama3.2-3b-instruct_q40.m",
        "tokenizer": "/home/byh/B01/models/llama3.1_instruct_q40/dllama_tokenizer_llama_3_1.t",
        "stage_size": 7,
    },
    "8b": {
        "model": "/home/byh/B01/models/qwen3_8b_q40/dllama_model_qwen3_8b_q40.m",
        "tokenizer": "/home/byh/B01/models/qwen3_8b_q40/dllama_tokenizer_qwen3_8b.t",
        "stage_size": 9,
    },
    "14b": {
        "model": "/home/byh/B01/models/qwen3_14b_q40/dllama_model_qwen3_14b_q40.m",
        "tokenizer": "/home/byh/B01/models/qwen3_14b_q40/dllama_tokenizer_qwen3_14b.t",
        "stage_size": 10,
    },
}

SCRUB = (
    "DLLAMA_BACKGROUND_PRECOPY",
    "DLLAMA_PIPELIVE_PATCH",
    "DLLAMA_PIPELIVE_ARM_POS",
    "DLLAMA_PIPELIVE_CHUNK",
    "DLLAMA_PIPELIVE_TAU",
    "DLLAMA_EPISODE_SCRIPT",
    "DLLAMA_TPOT_MIN_PP_GAIN_MS",
    "EDGEVISOR_JIT_MODE",
    "EDGEVISOR_ABLATION_LOG_PATH",
    "EDGEVISOR_SHADOW_KV_MODE",
    "DLLAMA_IGNORE_EOS",
    "DLLAMA_MARK_POS",
)


def nvsmi(*args: str) -> None:
    cmd = [
        "docker", "run", "--rm", "--privileged", "--pid=host",
        "-v", "/usr/bin/nvidia-smi:/host/nvidia-smi:ro",
        "-v", "/lib64/ld-linux-x86-64.so.2:/lib64/ld-linux-x86-64.so.2:ro",
        "-v", "/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:ro",
        "--device=/dev/nvidiactl", "--device=/dev/nvidia-uvm",
        "--device=/dev/nvidia0", "--device=/dev/nvidia1",
        "--device=/dev/nvidia2", "--device=/dev/nvidia3",
        "--entrypoint", "/host/nvidia-smi", "b02-gw4t4:latest",
        *args,
    ]
    subprocess.check_call(cmd)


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


def send_plan(req: dict) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(5.0)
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


def steps_for(frontier: int, chunk: int) -> int:
    # PipeLive copies about one chunk per new token. Give every arm the same
    # horizon so episode time is comparable, and so the patch can finish.
    return frontier + frontier // chunk + 128


def parse_run(log_path: pathlib.Path, ablation: pathlib.Path) -> dict:
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    mark = re.search(r"\[e1-mark\] pos=(\d+) t_mono_ns=(\d+)", text)
    end = re.search(r"\[e1-end\] pos=(\d+) t_mono_ns=(\d+)", text)
    armed = re.search(r"\[pipelive\] residual within tau, switch armed at pos=(\d+)", text)
    tok = re.findall(
        r"Prediction \(root wall-clock\)\s+nTokens: (\d+)\s+tokens/s:\s*([0-9.]+)",
        text,
    )
    events = []
    if ablation.exists():
        for line in ablation.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("event_id") == "pp_migration_recover":
                events.append(ev)
    last = events[-1] if events else {}
    mark_ns = int(mark.group(2)) if mark else None
    end_ns = int(end.group(2)) if end else None
    recover_ns = last.get("t_mono_ns")
    decision_ms = None
    episode_ms = None
    if mark_ns is not None and isinstance(recover_ns, (int, float)):
        decision_ms = (float(recover_ns) - mark_ns) / 1e6
    if mark_ns is not None and end_ns is not None:
        episode_ms = (end_ns - mark_ns) / 1e6
    return {
        "mark_pos": int(mark.group(1)) if mark else None,
        "end_pos": int(end.group(1)) if end else None,
        "switch_armed_pos": int(armed.group(1)) if armed else None,
        "decision_to_switch_ms": decision_ms,
        "episode_from_trigger_ms": episode_ms,
        "stall_time_ms": last.get("stall_time_ms"),
        "state_transfer_bytes": last.get("state_transfer_bytes"),
        "recompute_tokens_or_layers": last.get("recompute_tokens_or_layers"),
        "fallback_reason": last.get("fallback_reason"),
        "apply_success": last.get("apply_success"),
        "trigger_pos_logged": last.get("trigger_pos"),
        "pred_tokens": int(tok[-1][0]) if tok else None,
        "pred_tokens_per_s": float(tok[-1][1]) if tok else None,
    }


def run_arm(label: str, frontier: int, spec: dict, args, out_dir: pathlib.Path) -> dict:
    run_dir = out_dir / f"f{frontier}" / label
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "result.json").exists() and not args.force:
        print(f"[{label} f={frontier}] already done", flush=True)
        return json.loads((run_dir / "result.json").read_text())

    ablation = run_dir / "ablation.jsonl"
    if ablation.exists():
        ablation.unlink()
    if os.path.exists(PLAN_SOCK):
        os.unlink(PLAN_SOCK)

    steps = min(steps_for(frontier, args.chunk), max(frontier + 8, args.max_seq_len - 1))
    env = os.environ.copy()
    for key in SCRUB:
        env.pop(key, None)
    env.update({
        "EDGEVISOR_ABLATION_LOG_PATH": str(ablation),
        "EDGEVISOR_JIT_MODE": "greedy",
        "DLLAMA_TPOT_MIN_PP_GAIN_MS": "1000000000",
        "DLLAMA_IGNORE_EOS": "1",
        "DLLAMA_MARK_POS": str(frontier),
        "DLLAMA_PIPELIVE_CHUNK": str(args.chunk),
        "DLLAMA_PIPELIVE_TAU": str(args.tau),
    })
    migrate = label != "bounded"
    if label == "transfer":
        env["EDGEVISOR_SHADOW_KV_MODE"] = "disabled_transfer"
    elif label == "replay":
        env["EDGEVISOR_SHADOW_KV_MODE"] = "disabled_recompute"
    elif label == "pipelive":
        env["EDGEVISOR_SHADOW_KV_MODE"] = "disabled_transfer"
        env["DLLAMA_PIPELIVE_PATCH"] = "1"
        env["DLLAMA_PIPELIVE_ARM_POS"] = str(frontier)
    elif label == "ev_hit":
        env["EDGEVISOR_SHADOW_KV_MODE"] = "enabled"
    elif label != "bounded":
        raise ValueError(label)

    print(f"[{label} f={frontier}] clamp GPU {SOURCE_GPU} to {CLAMP_MHZ} MHz, steps={steps}", flush=True)
    nvsmi("-lgc", f"{CLAMP_MHZ},{CLAMP_MHZ}", "-i", str(SOURCE_GPU))
    workers = []
    logs = []
    try:
        for stage in range(1, N_STAGES):
            port = BASE_PORT + (stage - 1)
            log = (run_dir / f"worker_gpu{stage}.log").open("w")
            logs.append(log)
            workers.append(subprocess.Popen(
                [str(DLLAMA), "worker", "--port", str(port), "--model", spec["model"],
                 "--gpu-index", str(stage), "--nthreads", "4"],
                stdout=log, stderr=subprocess.STDOUT,
            ))
        for stage in range(1, N_STAGES):
            if not wait_for_port(BASE_PORT + (stage - 1)):
                return {"label": label, "frontier": frontier, "error": "worker_listen"}

        ratios = "*".join(f"1@{spec['stage_size']}" for _ in range(N_STAGES))
        cmd = [
            str(DLLAMA), "inference",
            "--model", spec["model"], "--tokenizer", spec["tokenizer"],
            "--prompt", args.prompt, "--steps", str(steps),
            "--max-seq-len", str(args.max_seq_len), "--nthreads", "8", "--gpu-index", "0",
            "--workers", *[f"127.0.0.1:{BASE_PORT + i}" for i in range(N_STAGES - 1)],
            "--ratios", ratios, "--verbose", "--auto",
        ]
        root_log_path = run_dir / "root.log"
        root_log = root_log_path.open("w")
        root = subprocess.Popen(cmd, env=env, stdout=root_log, stderr=subprocess.STDOUT)
        injected = {}
        try:
            if migrate:
                if not wait_for_socket(PLAN_SOCK):
                    print(f"[{label}] plan socket missing", file=sys.stderr)
                else:
                    # PipeLive's real switch is pulled forward in-process.
                    # The injected trigger is only a backstop at the last step.
                    trigger = steps - 1 if label == "pipelive" else frontier
                    injected = send_plan({
                        "op": "set_pp_migration",
                        "cmd": {
                            "seq": 1,
                            "mode": "exact",
                            "stageIndex": 0,
                            "fromNodeIndex": 2,
                            "toNodeIndex": 1,
                            "layerCount": 1,
                            "triggerPos": trigger,
                            "triggerLayer": 0,
                        },
                    })
                    print(f"[{label} f={frontier}] injected ok={injected.get('ok')}", flush=True)
            root.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            root.kill()
            root.wait(timeout=20)
        finally:
            root_log.close()
    finally:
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
        try:
            nvsmi("-rgc", "-i", str(SOURCE_GPU))
        except subprocess.CalledProcessError as exc:
            print(f"clock reset failed: {exc}", file=sys.stderr)

    parsed = parse_run(run_dir / "root.log", ablation)
    result = {
        "label": label,
        "frontier": frontier,
        "steps": steps,
        "clamp_mhz": CLAMP_MHZ,
        "source_gpu": SOURCE_GPU,
        "route": "2->1",
        "injection": injected if migrate else None,
        **parsed,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(
        f"[{label} f={frontier}] decision_ms={parsed['decision_to_switch_ms']} "
        f"episode_ms={parsed['episode_from_trigger_ms']} stall_ms={parsed['stall_time_ms']} "
        f"bytes={parsed['state_transfer_bytes']} recompute={parsed['recompute_tokens_or_layers']} "
        f"reason={parsed['fallback_reason']}",
        flush=True,
    )
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", default="8b", choices=sorted(MODELS))
    ap.add_argument("--frontiers", default="1024")
    ap.add_argument("--arms", default="bounded,transfer,replay,pipelive,ev_hit")
    ap.add_argument("--prompt", default="Explain the history and construction of the Eiffel Tower.")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--tau", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=32768)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spec = MODELS[args.model_key]
    out_dir = pathlib.Path(args.out) / args.model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    frontiers = [int(part) for part in args.frontiers.split(",") if part]
    arms = [part.strip() for part in args.arms.split(",") if part.strip()]
    results = []
    for frontier in frontiers:
        for arm in arms:
            results.append(run_arm(arm, frontier, spec, args, out_dir))
            summary = out_dir / "summary.json"
            summary.write_text(json.dumps(results, indent=2))
    ok = all(r.get("error") is None and (
        r["label"] == "bounded" or r.get("apply_success") is True
    ) for r in results)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
