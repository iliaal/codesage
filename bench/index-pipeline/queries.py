#!/usr/bin/env python3
"""Time query commands on a base and a head index, interleaved.

Usage: queries.py BASE_BINARY HEAD_BINARY BASE_PROJECT HEAD_PROJECT QUERIES [ROUNDS]

Each PROJECT must already hold an index built by its own binary: an index
format change can leave the two binaries unable to read each other's index.
QUERIES holds one command per line (arguments after the binary, shell-quoted).
Rounds alternate base/head order. Exit status, stdout and stderr are compared
with each project path replaced by a placeholder; a command whose output
varies run to run (a `cost.ms` field, a capped resolution budget) reports
more than one variant.
"""
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path


def run(binary, project, args):
    start = time.perf_counter()
    done = subprocess.run([binary, *args], cwd=project, capture_output=True)
    out = b"exit %d\n" % done.returncode + done.stdout + done.stderr
    return time.perf_counter() - start, out.replace(project.encode(), b"<project>")


def main():
    base, head, base_dir, head_dir = (str(Path(arg).resolve()) for arg in sys.argv[1:5])
    queries = [shlex.split(line) for line in Path(sys.argv[5]).read_text().splitlines()
               if line.strip() and not line.startswith("#")]
    rounds = int(sys.argv[6]) if len(sys.argv) > 6 else 5
    sides = [("base", base, base_dir), ("head", head, head_dir)]
    for args in queries:
        times = {"base": [], "head": []}
        outputs = {"base": set(), "head": set()}
        for i in range(rounds):
            for name, binary, project in sides if i % 2 == 0 else sides[::-1]:
                elapsed, out = run(binary, project, args)
                times[name].append(elapsed * 1000)
                outputs[name].add(out)
        medians = {name: statistics.median(samples) for name, samples in times.items()}
        spread = {name: f"[{min(s):.0f}-{max(s):.0f}]" for name, s in times.items()}
        same = "identical" if outputs["base"] == outputs["head"] and len(outputs["base"]) == 1 \
            else f"variants base={len(outputs['base'])} head={len(outputs['head'])} " \
                 f"shared={len(outputs['base'] & outputs['head'])}"
        print(f"{shlex.join(args)}: base {medians['base']:.0f} ms {spread['base']}, "
              f"head {medians['head']:.0f} ms {spread['head']}, "
              f"time {medians['head'] / medians['base'] - 1:+.1%}, n={rounds}, output {same}",
              flush=True)


main()
