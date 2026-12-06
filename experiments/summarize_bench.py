"""Tables from bench_rebuttal.jsonl: peak memory vs N (single chunk vs fixed chunk, fwd and
grad), MAT for reference, cost vs number of types K, and chunk-equivalence diffs.
Usage: python summarize_bench.py [bench_rebuttal.jsonl]"""
import json
import sys
from collections import defaultdict

rows = []
for line in open(sys.argv[1] if len(sys.argv) > 1 else "bench_rebuttal.jsonl"):
    try:
        rows.append(json.loads(line))
    except json.JSONDecodeError:
        pass

errs = [r for r in rows if "error" in r and r["error"] != "OOM"]
for r in errs:
    print("ERROR:", r)

mem = defaultdict(dict)
for r in rows:
    if r.get("bench") == "mem" and "error" not in r:
        tag = "mat" if r["model"] == "mat" else f"{r['model']}_C{'N' if r['C'] == r['N'] else r['C']}"
        mem[(r["mode"], tag)][r["N"]] = r
    elif r.get("bench") == "mem" and r.get("error") == "OOM":
        m, n, c, mode = r["args"]
        tag = "mat" if m == "mat" else f"{m}_C{'N' if c == '0' else c}"
        mem[(mode, tag)][int(n)] = {"peak_MB": "OOM", "ms": "OOM"}

for mode in ("fwd", "grad"):
    ns = sorted({n for (md, _), d in mem.items() if md == mode for n in d})
    print(f"\n== peak memory (MB) / time (ms), {mode} ==")
    print(f"  {'variant':<12}" + "".join(f"{n:>16}" for n in ns))
    for tag in ("het_CN", "het_C128", "het_C1024", "pad_CN", "pad_C128", "pad_C1024", "mat"):
        d = mem.get((mode, tag), {})
        cell = lambda r: (f"{r['peak_MB']}" if r["peak_MB"] == "OOM"
                          else f"{r['peak_MB']:.0f}/{r['ms']:.1f}")
        print(f"  {tag:<12}" + "".join(f"{cell(d[n]) if n in d else '-':>16}" for n in ns))
    # growth factor per doubling for the fixed-chunk variants
    for tag in ("het_C128", "het_C1024", "pad_C128", "pad_C1024"):
        d = {n: r for n, r in mem.get((mode, tag), {}).items() if r["peak_MB"] != "OOM"}
        ks = sorted(d)
        if len(ks) > 1:
            g = [d[b]["peak_MB"] / d[a]["peak_MB"] for a, b in zip(ks, ks[1:])]
            print(f"  {tag} memory ratio per doubling of N: " + ", ".join(f"{x:.2f}" for x in g))

print("\n== cost vs number of types K ==")
k = [r for r in rows if r.get("bench") == "k" and "error" not in r]
for n, t in sorted({(r["N"], r["T"]) for r in k}):
    print(f"  N={n}, T={t}")
    pad = [r for r in k if r["model"] == "pad" and r["N"] == n]
    for r in pad:
        print(f"    {'Sable-Pad':<10} K=1   train {r['train_ms']:7.1f} ms  infer "
              f"{r.get('infer_ms', float('nan')):6.1f} ms  peak {r['peak_MB']:7.0f} MB  "
              f"state {r['hstate_KB']:6.1f} KB  params {r['params']}")
    for model in ("het", "film"):
        for r in sorted((r for r in k if r["model"] == model and r["N"] == n), key=lambda r: r["K"]):
            print(f"    {model:<10} K={r['K']:<3} train {r['train_ms']:7.1f} ms  infer "
                  f"{r.get('infer_ms', float('nan')):6.1f} ms  peak {r['peak_MB']:7.0f} MB  "
                  f"state {r['hstate_KB']:6.1f} KB  params {r['params']}")

print("\n== chunk equivalence (max |diff| of value / log-prob, chunked vs single chunk) ==")
for r in rows:
    if r.get("bench") == "equiv":
        print(f"  {r.get('model', 'het')}: N={r.get('N')} C={r.get('C')} -> {r.get('max_abs_diff_value_logp')}")
