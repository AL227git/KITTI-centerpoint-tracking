#!/usr/bin/env python3
"""Export per-epoch metrics from OpenPCDet's own logs and TensorBoard events.

Read-only toward the training run; writes atomic CSV/JSON summaries under history/.
No torch, CUDA, or model checkpoint loading is required by this exporter.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from collections import defaultdict
from statistics import fmean

NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:inf|nan)"
TRAIN = re.compile(r"Train:\s*(\d+)\s*/\s*(\d+).*?\[\s*(\d+)\s*/\s*(\d+)", re.I)
PERFORMANCE = re.compile(r"Performance of EPOCH\s+(\d+)", re.I)
EPOCH_PATH = re.compile(r"epoch_(\d+)$", re.I)
AP_HEADER = re.compile(r"\b(Car|Pedestrian|Cyclist)\s+AP_R40@\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)", re.I)
AP_LINE = re.compile(r"\b(bbox|bev|3d|aos)\s+AP:\s*(" + NUM + r")\s*,\s*(" + NUM + r")\s*,\s*(" + NUM + r")", re.I)
CLASSES = {"car": 0.7, "pedestrian": 0.5, "cyclist": 0.5}
DIFFICULTIES = ("easy", "moderate", "hard")
BASE_COLUMNS = ["epoch", "steps", "last_global_step", "train_loss_mean", "train_loss_source", "train_loss_last", "lr_last", "train_seconds", "data_seconds_mean", "forward_seconds_mean", "batch_seconds_mean", "train_frames_per_second", "checkpoint_saved", "val_seconds_per_frame", "val_frames_per_second", "val_recall_0.3", "val_recall_0.5", "val_recall_0.7", "val_pred_objects_mean", "val_map3d_r40_moderate"]


def number(raw):
    try:
        val = float(raw)
        return val if math.isfinite(val) else None
    except (ValueError, TypeError):
        return None


def capture(line, pattern):
    m = re.search(pattern, line, re.I)
    return tuple(number(x) for x in m.groups()) if m else ()


def elapsed_seconds(s):
    total = 0
    for part in s.split(":"):
        total = total * 60 + int(part)
    return total


def set_if(row, name, value):
    if value is not None:
        row[name] = value


def log_files(run):
    # The native file is usually log_train_*.txt; other releases use train_*.log.
    paths = {p for p in run.glob("*train*") if p.is_file() and p.suffix in (".txt", ".log")}
    eval_dir = run / "eval"
    if eval_dir.exists():
        paths.update(p for p in eval_dir.rglob("*") if p.is_file() and
                     (p.name.startswith(("log_eval", "eval_epoch")) or p.name == "official_ap40.txt")
                     and p.suffix in (".txt", ".log"))
    return sorted(paths, key=lambda p: (p.stat().st_mtime_ns, str(p)))


def read_logs(run, batch_size):
    rows = {}
    for path in log_files(run):
        epoch = next((int(m.group(1)) for part in reversed(path.parts) if (m := EPOCH_PATH.fullmatch(part))), None)
        ap_class = None
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                m = TRAIN.search(line)
                if m:
                    e, _, cur, steps = map(int, m.groups())
                    if cur != steps - 1:  # completed epoch only
                        continue
                    row = rows.setdefault(e, {"epoch": e})
                    row["steps"] = steps
                    loss = capture(line, r"\bLoss:\s*(" + NUM + r")\s*\((" + NUM + r")\)")
                    if loss:
                        row.update(train_loss_last=loss[0], train_loss_mean=loss[1], train_loss_source="training_log")
                    lr = capture(line, r"\bLR:\s*(" + NUM + r")")
                    if lr:
                        set_if(row, "lr_last", lr[0])
                    step = re.search(r"\bAcc_iter\s+(\d+)", line)
                    row["last_global_step"] = int(step.group(1)) if step else e * steps
                    elapsed = re.search(r"Time cost:\s*(\d+(?::\d+)+)/", line)
                    if elapsed:
                        row["train_seconds"] = seconds = elapsed_seconds(elapsed.group(1))
                        if batch_size and seconds > 0:
                            row["train_frames_per_second"] = steps * batch_size / seconds
                    for label, col in (("Data", "data_seconds_mean"), ("Forward", "forward_seconds_mean"), ("Batch", "batch_seconds_mean")):
                        vals = capture(line, label + r" time:\s*(" + NUM + r")\s*\((" + NUM + r")\)")
                        if vals:
                            set_if(row, col, vals[1])
                    continue
                m = PERFORMANCE.search(line)
                if m:
                    epoch, ap_class = int(m.group(1)), None
                    rows.setdefault(epoch, {"epoch": epoch})
                    continue
                if epoch is None:
                    continue
                m = AP_HEADER.search(line)
                if m:
                    name = m.group(1).lower()
                    ap_class = name if all(abs(float(v) - CLASSES[name]) < 1e-6 for v in m.groups()[1:]) else None
                    continue
                # Prevent relaxed/11-point AP blocks from being incorrectly stored as R40.
                if re.search(r"\bAP(?:_R\d+)?@", line, re.I):
                    ap_class = None
                m = AP_LINE.search(line)
                if m and ap_class:
                    row = rows.setdefault(epoch, {"epoch": epoch})
                    for difficulty, val in zip(DIFFICULTIES, m.groups()[1:]):
                        set_if(row, f"val_{ap_class}_{m.group(1).lower()}_r40_{difficulty}", number(val))
                for pat, column in [(r"sec_per_example:\s*(" + NUM + r")", "val_seconds_per_frame"), (r"Average predicted number of objects\(\d+ samples\):\s*(" + NUM + r")", "val_pred_objects_mean")]:
                    vals = capture(line, pat)
                    if vals:
                        set_if(rows.setdefault(epoch, {"epoch": epoch}), column, vals[0])
                m = re.search(r"recall_rcnn_(0\.[357]):\s*(" + NUM + r")", line, re.I)
                if m:
                    set_if(rows.setdefault(epoch, {"epoch": epoch}), "val_recall_" + m.group(1), number(m.group(2)))
    return rows


def tb_enrich(run, rows):
    """Use all available scalar events, never estimate missing iterations."""
    tb = run / "tensorboard"
    if not tb.is_dir() or not list(tb.glob("events.out.tfevents.*")):
        return
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print("TensorBoard unavailable; using native log summaries.", file=sys.stderr)
        return
    acc = EventAccumulator(str(tb), size_guidance={"scalars": 0})
    acc.Reload()
    bounds = sorted((r["last_global_step"] - r["steps"], r["last_global_step"], e) for e, r in rows.items() if "steps" in r and "last_global_step" in r)
    # Process each tag once; latest wall time wins if a resumed run writes the same step twice.
    from bisect import bisect_left
    ends = [hi for _, hi, _ in bounds]
    for tag in acc.Tags().get("scalars", []):
        values = {}
        for event in acc.Scalars(tag):
            prev = values.get(event.step)
            if prev is None or event.wall_time >= prev.wall_time:
                values[event.step] = event
        grouped = defaultdict(list)
        for step, event in values.items():
            j = bisect_left(ends, step)
            if j < len(bounds) and bounds[j][0] < step <= bounds[j][1]:
                grouped[bounds[j][2]].append((step, event.value))
        normalized = re.sub(r"[^a-z0-9]+", "_", tag.lower()).strip("_")
        for epoch, samples in grouped.items():
            row = rows[epoch]
            samples.sort()
            finite = [float(v) for _, v in samples if math.isfinite(v)]
            full = len(samples) == row["steps"]
            prefix = "tb_" + normalized
            row[prefix + "_count"] = len(samples)
            row[prefix + "_nonfinite_count"] = len(samples) - len(finite)
            row[prefix + "_mean_finite"] = fmean(finite) if finite else None
            row[prefix + "_last"] = number(samples[-1][1])
            if normalized in ("loss", "train_loss") and full:
                row["train_loss_mean"] = fmean(finite) if len(finite) == len(samples) else None
                row["train_loss_source"] = "tensorboard_all_steps"
                row["train_nonfinite_loss_steps"] = len(samples) - len(finite)
            if normalized in ("learning_rate", "train_learning_rate", "lr", "train_lr") and full and finite:
                row["lr_mean"] = fmean(finite)
                row["lr_min"] = min(finite)
                row["lr_max"] = max(finite)
                row["lr_last"] = number(samples[-1][1])


def summarize(run, batch_size, use_tb=True):
    rows = read_logs(run, batch_size)
    if use_tb:
        try:
            tb_enrich(run, rows)
        except Exception as exc:
            # Never fail the training command because an event file is incomplete or incompatible.
            print(f"TensorBoard read failed; retaining log summaries: {exc}", file=sys.stderr)
    for e, row in rows.items():
        row["checkpoint_saved"] = (run / "ckpt" / f"checkpoint_epoch_{e}.pth").is_file()
        if row.get("val_seconds_per_frame", 0) > 0:
            row["val_frames_per_second"] = 1 / row["val_seconds_per_frame"]
        aps = [row.get(f"val_{c}_3d_r40_moderate") for c in CLASSES]
        if all(v is not None for v in aps):
            row["val_map3d_r40_moderate"] = fmean(aps)
    return [rows[e] for e in sorted(rows)]


def save(run, rows):
    if not rows:
        return
    out = run / "history"
    out.mkdir(parents=True, exist_ok=True)
    fields = BASE_COLUMNS + sorted(set().union(*(r.keys() for r in rows)) - set(BASE_COLUMNS))
    # Atomic replacement keeps readable files even if training is killed mid-write.
    for filename in ("epoch_history.csv", "epoch_history.json"):
        target = out / filename
        tmp = out / (filename + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            if filename.endswith(".csv"):
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
            else:
                json.dump({"epochs": rows, "ap40_unit": "percent", "recall_unit": "fraction"}, f, indent=2, allow_nan=False)
                f.write("\n")
        os.replace(tmp, target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path, help="OpenPCDet experiment output directory (contains ckpt/ and tensorboard/)")
    p.add_argument("--batch-size", type=int, default=2, help="Global training batch size for throughput; default 2")
    p.add_argument("--interval", type=float, default=20, help="Seconds between log checks")
    p.add_argument("--watch", action="store_true", help="Update history until Ctrl+C")
    p.add_argument("--no-tensorboard", action="store_true", help="Use native logs only")
    p.add_argument("--run", nargs=argparse.REMAINDER, help="Launch a training or test command and monitor it automatically; must be last")
    args = p.parse_args()
    if args.batch_size <= 0 or args.interval <= 0:
        p.error("batch-size and interval must be positive")
    if args.watch and args.run:
        p.error("choose either --watch or --run")
    run = args.run_dir.resolve()
    if not (args.watch or args.run) and not run.is_dir():
        p.error(f"run directory not found: {run}")
    proc = subprocess.Popen(args.run) if args.run else None
    last_signature = None
    last_rows = None
    last_tb = 0.0
    retry_pending = False
    def update(force=False):
        nonlocal last_signature, last_rows, last_tb, retry_pending
        # Re-read TB only when the completed epoch set changes or periodically; log scan is cheap.
        rows = summarize(run, args.batch_size, use_tb=False)
        signature = json.dumps(rows, sort_keys=True, allow_nan=False)
        now = time.monotonic()
        changed = signature != last_signature
        retry = retry_pending and now - last_tb >= 120
        if force or changed or retry:
            if rows and not args.no_tensorboard:
                rows = summarize(run, args.batch_size, use_tb=True)
                last_tb = now
                # One delayed pass allows the writer to flush final step events.
                retry_pending = changed and not force
            else:
                retry_pending = False
            if rows != last_rows:
                save(run, rows)
                if rows:
                    print(f"[history] {len(rows)} epoch(s) -> {run / 'history' / 'epoch_history.csv'}", flush=True)
                last_rows = rows
            last_signature = signature
    try:
        if proc or args.watch:
            while proc is None or proc.poll() is None:
                update()
                time.sleep(args.interval)
            update(force=True)
            return proc.returncode
        update(force=True)
        if not last_rows:
            print("No completed epoch records found. Check the run directory and native training logs.", file=sys.stderr)
            return 1
        return 0
    except KeyboardInterrupt:
        if proc and proc.poll() is None:
            proc.terminate()
            proc.wait()
        update(force=True)
        return 130 if proc else 0


if __name__ == "__main__":
    raise SystemExit(main())
