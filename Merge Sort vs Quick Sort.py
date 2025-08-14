#!/usr/bin/env python3
"""
Merge Sort vs Quick Sort — Experimental Comparison
- Two separate implementations (no shared helpers)
- Measures median runtime and peak memory across sizes and data shapes
- Saves CSV + PNG plots next to this script in an 'merge_quick_outputs' folder
- Optional --show to display plots in a window
"""

import argparse
import csv
import random
import statistics as stats
import time
import tracemalloc
from typing import Callable, Dict, Iterable, List, Tuple, TypeVar, Dict as TDict
from pathlib import Path

import matplotlib.pyplot as plt

T = TypeVar("T")

# ----------------------------
# Quick Sort (in-place, randomized Hoare partition, insertion cutoff, iterative)
# ----------------------------

def _qs_insertion(a: List[T], lo: int, hi: int, key: Callable[[T], T]):
    for i in range(lo + 1, hi + 1):
        x = a[i]
        kx = key(x)
        j = i - 1
        while j >= lo and key(a[j]) > kx:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = x

def _qs_partition_hoare(a: List[T], lo: int, hi: int, key: Callable[[T], T]) -> int:
    p = random.randint(lo, hi)
    a[lo], a[p] = a[p], a[lo]
    pv = key(a[lo])
    i, j = lo - 1, hi + 1
    while True:
        i += 1
        while key(a[i]) < pv:
            i += 1
        j -= 1
        while key(a[j]) > pv:
            j -= 1
        if i >= j:
            return j
        a[i], a[j] = a[j], a[i]

def quick_sort(arr: List[T], key: Callable[[T], T] = lambda x: x) -> None:
    if len(arr) <= 1:
        return
    CUTOFF = 24
    stack: List[Tuple[int, int]] = [(0, len(arr) - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo + 1 <= CUTOFF:
            _qs_insertion(arr, lo, hi, key)
            continue
        m = _qs_partition_hoare(arr, lo, hi, key)
        left_len = m - lo + 1
        right_len = hi - (m + 1) + 1
        if left_len < right_len:
            if m + 1 <= hi:
                stack.append((m + 1, hi))
            if lo <= m:
                stack.append((lo, m))
        else:
            if lo <= m:
                stack.append((lo, m))
            if m + 1 <= hi:
                stack.append((m + 1, hi))

# ----------------------------
# Merge Sort (top-down, stable, reusable aux, insertion cutoff)
# ----------------------------

def _ms_insertion(a: List[T], lo: int, hi: int, key: Callable[[T], T]):
    for i in range(lo + 1, hi + 1):
        x = a[i]
        kx = key(x)
        j = i - 1
        while j >= lo and key(a[j]) > kx:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = x

def _ms_merge(a: List[T], aux: List[T], lo: int, mid: int, hi: int, key: Callable[[T], T]):
    aux[lo:hi+1] = a[lo:hi+1]
    i, j = lo, mid + 1
    for k in range(lo, hi + 1):
        if i > mid:
            a[k] = aux[j]; j += 1
        elif j > hi:
            a[k] = aux[i]; i += 1
        elif key(aux[j]) < key(aux[i]):
            a[k] = aux[j]; j += 1
        else:  # <= keeps stability
            a[k] = aux[i]; i += 1

def _ms_sort(a: List[T], aux: List[T], lo: int, hi: int, key: Callable[[T], T]):
    if hi <= lo:
        return
    CUTOFF = 24
    if hi - lo + 1 <= CUTOFF:
        _ms_insertion(a, lo, hi, key)
        return
    mid = (lo + hi) // 2
    _ms_sort(a, aux, lo, mid, key)
    _ms_sort(a, aux, mid + 1, hi, key)
    if key(a[mid]) <= key(a[mid + 1]):
        return  # already ordered, skip merge
    _ms_merge(a, aux, lo, mid, hi, key)

def merge_sort(arr: List[T], key: Callable[[T], T] = lambda x: x) -> None:
    if len(arr) <= 1:
        return
    aux = [None] * len(arr)
    _ms_sort(arr, aux, 0, len(arr) - 1, key)

# ----------------------------
# Data generators
# ----------------------------

def gen_data(kind: str, n: int) -> List[int]:
    if kind == "sorted":
        return list(range(n))
    if kind == "reversed":
        return list(range(n))[::-1]
    if kind == "random":
        rnd = random.Random(42)
        return [rnd.randint(0, 10**9) for _ in range(n)]
    if kind == "dupes":
        rnd = random.Random(42)
        return [rnd.randint(0, 1000) for _ in range(n)]
    if kind == "nearly":
        arr = list(range(n))
        rnd = random.Random(42)
        swaps = max(1, n // 10)
        for _ in range(swaps):
            i = rnd.randrange(n); j = rnd.randrange(n)
            arr[i], arr[j] = arr[j], arr[i]
        return arr
    raise ValueError(f"Unknown kind: {kind}")

# ----------------------------
# Measurement utilities
# ----------------------------

def measure(func: Callable[[List[T]], None], base: List[T]) -> Tuple[float, int]:
    b = base[:]  # Fair copy
    tracemalloc.start()
    t0 = time.perf_counter()
    func(b)
    dt = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert b == sorted(base), "Sort failed correctness check"
    return dt, peak

def run_experiments(sizes: Iterable[int], kinds: Iterable[str], reps: int = 3) -> List[TDict[str, float]]:
    rows: List[TDict[str, float]] = []
    algos: Dict[str, Callable[[List[T]], None]] = {
        "quick_sort": quick_sort,
        "merge_sort": merge_sort,
    }
    for kind in kinds:
        for n in sizes:
            base = gen_data(kind, n)
            for name, fn in algos.items():
                times, peaks = [], []
                for _ in range(reps):
                    dt, pk = measure(fn, base)
                    times.append(dt); peaks.append(pk)
                rows.append({
                    "algorithm": name,
                    "kind": kind,
                    "n": int(n),
                    "time_sec_median": float(stats.median(times)),
                    "peak_bytes_median": int(stats.median(peaks)),
                })
    return rows

# ----------------------------
# Plot helpers (each chart its own figure; no explicit colors/styles)
# ----------------------------

def plot_time(results: List[TDict[str, float]], kind: str, out_png: Path, show: bool = False):
    subset = [r for r in results if r["kind"] == kind]
    ns = sorted({int(r["n"]) for r in subset})
    algos = sorted({r["algorithm"] for r in subset})
    fig = plt.figure()
    for algo in algos:
        ys = [next(r["time_sec_median"] for r in subset if r["algorithm"] == algo and int(r["n"]) == n) for n in ns]
        plt.plot(ns, ys, marker="o", label=algo)
    plt.title(f"Runtime vs Size — {kind}")
    plt.xlabel("n")
    plt.ylabel("Median time (s)")
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_png, dpi=160)
    if show:
        plt.show()
    plt.close(fig)

def plot_memory(results: List[TDict[str, float]], kind: str, out_png: Path, show: bool = False):
    subset = [r for r in results if r["kind"] == kind]
    ns = sorted({int(r["n"]) for r in subset})
    algos = sorted({r["algorithm"] for r in subset})
    fig = plt.figure()
    for algo in algos:
        ys = [next(r["peak_bytes_median"] for r in subset if r["algorithm"] == algo and int(r["n"]) == n) for n in ns]
        plt.plot(ns, ys, marker="o", label=algo)
    plt.title(f"Peak memory vs Size — {kind}")
    plt.xlabel("n")
    plt.ylabel("Median peak bytes")
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_png, dpi=160)
    if show:
        plt.show()
    plt.close(fig)

# ----------------------------
# CLI and main
# ----------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Merge Sort vs Quick Sort experimental comparison")
    p.add_argument("--sizes", type=int, nargs="+", default=[1000, 3000, 7000, 12000],
                   help="Problem sizes (default: 1000 3000 7000 12000)")
    p.add_argument("--kinds", type=str, nargs="+", default=["random", "sorted", "reversed"],
                   help="Data kinds (choose among: random sorted reversed dupes nearly)")
    p.add_argument("--reps", type=int, default=3, help="Repetitions per (algo, size, kind) (default: 3)")
    p.add_argument("--show", action="store_true", help="Display plots on screen in addition to saving PNGs")
    return p.parse_args()

def save_csv(rows: List[TDict[str, float]], path: Path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["algorithm", "kind", "n", "time_sec_median", "peak_bytes_median"])
        w.writeheader()
        w.writerows(rows)

def print_summary(rows: List[TDict[str, float]]):
    print("\n=== Summary (median times) ===")
    by_kind = {}
    for r in rows:
        by_kind.setdefault((r["kind"], r["n"]), {})[r["algorithm"]] = r["time_sec_median"]
    for (kind, n), d in sorted(by_kind.items()):
        a = "quick_sort"; b = "merge_sort"
        if a in d and b in d:
            faster = a if d[a] < d[b] else b
            print(f"{kind:8s} n={n:6d}  faster: {faster:10s}  (quick={d[a]:.4f}s, merge={d[b]:.4f}s)")
        else:
            print(f"{kind:8s} n={n:6d}  data incomplete")

def main():
    args = parse_args()

    # Always save in an outputs folder next to this script
    script_dir = Path(__file__).resolve().parent
    out_dir = script_dir / "merge_quick_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Run experiments
    print("Running experiments... (this may take a moment)")
    random.seed(123456)  # global seed (affects pivot choice etc.)
    rows = run_experiments(args.sizes, args.kinds, reps=args.reps)

    # Save CSV
    csv_path = out_dir / "sort_experiment_results.csv"
    save_csv(rows, csv_path)
    print(f"Saved results to: {csv_path}")

    # Make plots (time + memory per data kind)
    for kind in args.kinds:
        time_png = out_dir / f"time_{kind}.png"
        mem_png  = out_dir / f"mem_{kind}.png"
        plot_time(rows, kind, time_png, show=args.show)
        plot_memory(rows, kind, mem_png, show=args.show)
        print(f"Wrote plots: {time_png}  and  {mem_png}")

    # Console summary
    print_summary(rows)
    print("\nDone.")

if __name__ == "__main__":
    main()
