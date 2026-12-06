"""Summarise the idle-machine cost benchmarks (bench_idle.sh) and the mixed-modality run.
Usage: python summarize_bench_idle.py bench_idle_types.jsonl bench_idle_n.jsonl mixed_ppo_seeds.jsonl"""
import json
import sys

import numpy as np


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


types, nrows, mixed = (load(p) for p in sys.argv[1:4])

print("== cost vs number of types (N=16, T=32, B=16; train ms / step ms / peak GB)")
for r in types:
    if "error" in r:
        print("  ERROR", r)
pad = next(r for r in types if r.get("impl") == "pad")
print(f"  Sable-Pad: {pad['train_ms']:.1f} / {pad['act_ms']:.2f} / {pad['peak_MB'] / 1000:.2f}")
for G in (1, 2, 4, 8, 16):
    row = [f"G={G:>2}"]
    for impl in ("banks", "fast"):
        r = next((r for r in types if r.get("impl") == impl and r.get("G") == G), None)
        row.append("        --         " if r is None else
                   f"{r['train_ms']:7.1f} {r['act_ms']:5.2f} {r['peak_MB'] / 1000:6.2f}")
    print("  " + " | ".join(row))
f16 = next((r for r in types if r.get("impl") == "fast" and r.get("G") == 16), None)
b16 = next((r for r in types if r.get("impl") == "banks" and r.get("G") == 16), None)
if f16 and b16:
    print(f"  G=16: fast is {b16['train_ms'] / f16['train_ms']:.1f}x faster, "
          f"{b16['peak_MB'] / f16['peak_MB']:.1f}x less memory than per-bank")

print("\n== memory / time vs number of agents N (chunk 256 agents for het/pad; MAT unchunked)")
for r in nrows:
    if "error" in r:
        print("  ERROR", r)
for mode in ("fwd", "grad"):
    print(f"  [{mode}]  peak MB / ms")
    for m in ("het", "pad", "mat"):
        cells = []
        for N in (256, 1024, 4096, 16384):
            r = next((r for r in nrows if r.get("model") == m and r.get("N") == N
                      and r.get("mode") == mode), None)
            cells.append("     --      " if r is None else f"{r['peak_MB']:7.0f}/{r['ms']:6.1f}")
        st = next((r["hstate_KB"] for r in nrows if r.get("model") == m), None)
        print(f"    {m:<4} " + "  ".join(cells) + f"   state {st} KB")

print("\n== mixed discrete/continuous team (5 seeds, 600 PPO updates)")
ceil = mixed[0]["ceiling_single_modality"]
for lab in ("mixed", "single"):
    v = np.array([r["final_reward"] for r in mixed[1:] if r["method"] == lab])
    t = np.array([r["seconds"] for r in mixed[1:] if r["method"] == lab])
    print(f"  {lab:<7} reward {v.mean():.3f} +/- {v.std():.3f} (min {v.min():.3f}), "
          f"{t.mean():.0f} s per run (incl. compile)")
print(f"  best single-modality policy: {ceil:.3f} (max 2.0)")
