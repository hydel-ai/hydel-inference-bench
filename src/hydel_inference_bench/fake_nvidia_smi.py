#!/usr/bin/env python3
"""Fake nvidia-smi for local dry runs: emits CSV telemetry lines like
`nvidia-smi --query-gpu=power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu --format=csv,noheader,nounits -lms N`.
Power rises with a synthetic load so the trace integral is non-trivial."""
import math
import sys
import time

args = sys.argv[1:]
ms = 200
for a in args:
    if a.startswith("-lms"):
        ms = int(a[4:] or 200)
    elif a == "-lms":
        pass
if "-lms" in args:
    ms = int(args[args.index("-lms") + 1])
t0 = time.time()
while True:
    t = time.time() - t0
    load = 0.5 + 0.5 * math.sin(t / 3.0)
    power = 80 + 220 * load
    sm = 1200 + 600 * load
    print(f"{power:.2f}, {sm:.0f}, 1593, {45 + 20 * load:.0f}, {int(100 * load)}", flush=True)
    time.sleep(ms / 1000.0)
