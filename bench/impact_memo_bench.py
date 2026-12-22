#!/usr/bin/env python3
"""Compare two CodeSage binaries on repeated impact/tests-for commands.

Alternates binary order across rounds so cache warmth and host drift affect
both sides equally, prints median/min/max wall time in ms and percent time
change, and checks that stdout is byte-identical when --check-equal is set.
"""

from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
import time


def run_once(binary: str, repo: str, args: list[str]) -> tuple[float, bytes]:
    start = time.perf_counter_ns()
    proc = subprocess.run(
        [binary, *args],
        cwd=repo,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000.0
    return elapsed_ms, proc.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Path to baseline codesage binary")
    parser.add_argument("--head", required=True, help="Path to candidate codesage binary")
    parser.add_argument("--repo", required=True, help="Path to indexed repository")
    parser.add_argument("--runs", type=int, default=5, help="Interleaved rounds (default: 5)")
    parser.add_argument("--check-equal", action="store_true", help="Require byte-identical stdout")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command after --")
    ns = parser.parse_args()
    args = ns.cmd[1:] if ns.cmd and ns.cmd[0] == "--" else ns.cmd
    if not args:
        parser.error("provide a codesage subcommand after --")

    # Warm the OS page cache once without counting the round.
    run_once(ns.base, ns.repo, args)
    run_once(ns.head, ns.repo, args)

    base_ms: list[float] = []
    head_ms: list[float] = []
    ref_base: bytes | None = None
    ref_head: bytes | None = None

    for i in range(ns.runs):
        order = [("base", ns.base), ("head", ns.head)]
        if i % 2 == 1:
            order.reverse()
        for label, binary in order:
            ms, out = run_once(binary, ns.repo, args)
            if label == "base":
                base_ms.append(ms)
                if ref_base is None:
                    ref_base = out
                elif out != ref_base:
                    raise SystemExit(f"base stdout drifted on round {i + 1}")
            else:
                head_ms.append(ms)
                if ref_head is None:
                    ref_head = out
                elif out != ref_head:
                    raise SystemExit(f"head stdout drifted on round {i + 1}")

    identical = ref_base == ref_head
    if ns.check_equal and not identical:
        raise SystemExit(
            f"stdout differs for {args}: base={len(ref_base or b'')}B head={len(ref_head or b'')}B"
        )

    b_med = statistics.median(base_ms)
    h_med = statistics.median(head_ms)
    pct = (h_med - b_med) / b_med * 100.0
    print(f"cmd: {' '.join(args)}")
    print(f"runs: {ns.runs} (interleaved, alternating order, 1 warmup dropped)")
    print(
        f"base ms: median={b_med:.1f} min={min(base_ms):.1f} max={max(base_ms):.1f} "
        f"samples={[round(x, 1) for x in base_ms]}"
    )
    print(
        f"head ms: median={h_med:.1f} min={min(head_ms):.1f} max={max(head_ms):.1f} "
        f"samples={[round(x, 1) for x in head_ms]}"
    )
    print(f"delta: {pct:+.1f}% time ({b_med / h_med:.2f}x) identical={identical}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
