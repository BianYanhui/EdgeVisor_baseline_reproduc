#!/usr/bin/env python3
"""Aggregate every bubble-coverage run into the matrix the paper needs.

Reads result.json files from several experiment directories. Layouts differ:
single-model sweeps put `<tag>/result.json` directly under the root, while the
matrix run nests them under `<model>/<tag>/result.json`. Both are handled.
"""
import json
import pathlib
import statistics as st
import sys

ROOTS = [
    "/tmp/ev_feas/run",
    "/tmp/ev_feas/sweep3b",
    "/tmp/ev_feas/sweep8b",
    "/tmp/ev_feas/sweep14b",
    "/tmp/ev_feas/matrix",
    "/tmp/ev_feas/small3b",
    "/tmp/ev_feas/sweep",
    "/tmp/ev_feas/fill",
]
MODELS = ["3b", "8b", "14b"]
SCENARIOS = ["web_search", "write", "code_review", "bash", "data_analysis"]
FRACTIONS = [0.5, 0.3333, 0.25, 0.125]


def result_paths():
    seen = []
    for root in ROOTS:
        r = pathlib.Path(root)
        if not r.exists():
            continue
        seen.extend(r.glob("*/result.json"))
        seen.extend(r.glob("*/*/result.json"))
    return seen


def record_from(path):
    """Turn one result.json into a flat row, or None if unusable."""
    try:
        r = json.loads(path.read_text())
    except Exception:
        return None
    if r.get("error"):
        return None
    nodes = r.get("per_node") or {}
    if not nodes:
        return None
    frac = r.get("shadow_fraction")
    if frac is None or frac <= 0:
        return None
    shadow = r.get("shadow") or {}
    if not shadow.get("calls"):
        return None
    shadow_s = shadow["total_ms"] / 1000.0
    idle_s = sum(v["idle_avail"] for v in nodes.values()) / 1000.0
    strict_s = sum(v["idle_strict"] for v in nodes.values()) / 1000.0
    wall_s = r["episode_wall_ms"] / 1000.0
    busy = 100.0 * sum(v["exec"] for v in nodes.values()) / max(
        sum(v["wall"] for v in nodes.values()), 1e-9)
    tool_s = r["tool_wait_ms"] / 1000.0
    return {
        "model": r["model"],
        "scenario": r["scenario"],
        "fraction": float(frac),
        "depth": r.get("shadow_depth"),
        "tokens": r["tokens"],
        "wall_s": wall_s,
        "tool_wait_s": tool_s,
        "shadow_s": shadow_s,
        "shadow_ms_per_call": shadow["mean_ms"],
        "idle_s": idle_s,
        "idle_strict_s": strict_s,
        "busy_pct": busy,
        "ratio_idle": idle_s / max(shadow_s, 1e-9),
        "ratio_idle_tw": (idle_s + tool_s) / max(shadow_s, 1e-9),
        "src": str(path),
    }


def load():
    best = {}
    for p in result_paths():
        rec = record_from(p)
        if rec is None:
            continue
        key = (rec["model"], rec["scenario"], round(rec["fraction"], 4))
        prev = best.get(key)
        # A config may have been run more than once; keep the longer episode,
        # which is the one that actually completed the scenario.
        if prev is None or rec["tokens"] > prev["tokens"]:
            best[key] = rec
    return best


def fmt_cell(data, m, s, f, field, suffix="x", width=9):
    r = data.get((m, s, f))
    if not r:
        return f"{'-':>{width}}"
    return f"{r[field]:>{width - 1}.1f}{suffix}"


def main():
    data = load()
    print(f"loaded {len(data)} usable runs")

    missing = [(m, s, f) for m in MODELS for s in SCENARIOS for f in FRACTIONS
               if (m, s, f) not in data]
    if missing:
        print(f"missing {len(missing)} cells: {missing}")
    print()

    head = f"{'model':>5} {'scenario':14} " + " ".join(
        f"{'1/' + str(round(1 / f)):>9}" for f in FRACTIONS)

    print("=" * len(head))
    print("Coverage  idle_avail / shadow_total   (>1 means the shadow pass hides)")
    print("=" * len(head))
    print(head)
    for m in MODELS:
        for s in SCENARIOS:
            cells = " ".join(fmt_cell(data, m, s, f, "ratio_idle") for f in FRACTIONS)
            print(f"{m:>5} {s:14} {cells}")
        print()

    print("=" * len(head))
    print("With tool wait  (idle_avail + tool_wait) / shadow_total")
    print("=" * len(head))
    print(head)
    for m in MODELS:
        for s in SCENARIOS:
            cells = " ".join(fmt_cell(data, m, s, f, "ratio_idle_tw") for f in FRACTIONS)
            print(f"{m:>5} {s:14} {cells}")
        print()

    print("=" * 60)
    print("Stage utilisation (busy share of token wall time)")
    print("=" * 60)
    for m in MODELS:
        vals = [r["busy_pct"] for k, r in data.items() if k[0] == m]
        if vals:
            print(f"  {m}: busy={st.mean(vals):5.1f}%  idle={100 - st.mean(vals):5.1f}%"
                  f"  (n={len(vals)} runs)")

    print()
    print("=" * 60)
    print("Shadow cost per call (ms), mean across scenarios")
    print("=" * 60)
    print(f"{'model':>5} " + " ".join(f"{'1/' + str(round(1 / f)):>9}" for f in FRACTIONS))
    for m in MODELS:
        cells = []
        for f in FRACTIONS:
            vals = [r["shadow_ms_per_call"] for k, r in data.items()
                    if k[0] == m and k[2] == round(f, 4)]
            cells.append(f"{st.mean(vals):>8.2f}" if vals else f"{'-':>9}")
        print(f"{m:>5} " + " ".join(cells))

    out = pathlib.Path("/tmp/ev_feas/matrix_summary.json")
    out.write_text(json.dumps(list(data.values()), indent=2, ensure_ascii=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    sys.exit(main())
