"""Merge the board's results/board folder (copied back with scp into a staging folder) into the laptop's
results/board without losing earlier data, whatever state the board's folder was in.

  uv run --no-sync python scripts/laptop/merge_board_results.py results_incoming/board
  uv run --no-sync python scripts/laptop/merge_board_results.py results_incoming/board --dry-run

- files in subfolders (runs/, latency_raw/, engines/, predictions/) and session/build/eval logs: copied when new;
  an existing file with different content is NOT overwritten (reported; the incoming copy is saved next to it
  as <name>.incoming)
- efficiency.csv, energy_windows.csv: rows are added when not already present (same header required)
- power.log, host_checks.txt: the longer text wins when one contains the other, else the incoming text is appended
Idempotent: running it twice changes nothing the second time.
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSVS = {"efficiency.csv", "energy_windows.csv"}
TEXTS = {"power.log", "host_checks.txt"}


def merge_csv(src, dst, dry):
    with open(src, newline="") as f:
        sr = list(csv.reader(f))
    if not dst.exists():
        print(f"  new   {dst.name}: {len(sr) - 1} rows")
        if not dry:
            shutil.copy2(src, dst)
        return
    with open(dst, newline="") as f:
        dr = list(csv.reader(f))
    if sr[0] != dr[0]:
        sys.exit(f"{dst.name}: header differs between the board's and the laptop's file; merge by hand")
    have = {tuple(r) for r in dr[1:]}
    add = [r for r in sr[1:] if tuple(r) not in have]
    print(f"  merge {dst.name}: +{len(add)} rows ({len(dr) - 1} existing)")
    if add and not dry:
        with open(dst, "a", newline="") as f:
            csv.writer(f).writerows(add)


def merge_text(src, dst, dry):
    a = src.read_text(errors="replace")
    if not dst.exists():
        print(f"  new   {dst.name}")
        if not dry:
            shutil.copy2(src, dst)
        return
    b = dst.read_text(errors="replace")
    if a in b:
        print(f"  same  {dst.name} (already contained)")
    elif b in a:
        print(f"  merge {dst.name}: incoming extends the existing text")
        if not dry:
            dst.write_text(a)
    else:
        print(f"  merge {dst.name}: appended incoming text")
        if not dry:
            dst.write_text(b + ("" if b.endswith("\n") else "\n") + a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("incoming", help="folder copied from the board (its results/board)")
    ap.add_argument("--dest", default=str(ROOT / "results" / "board"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    inc, dest = Path(args.incoming), Path(args.dest)
    if not inc.is_dir():
        sys.exit(f"{inc} is not a folder")
    dest.mkdir(parents=True, exist_ok=True)
    new = same = conflicts = 0
    for src in sorted(p for p in inc.rglob("*") if p.is_file()):
        rel = src.relative_to(inc)
        dst = dest / rel
        if not args.dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
        if len(rel.parts) == 1 and rel.name in CSVS:
            merge_csv(src, dst, args.dry_run)
        elif len(rel.parts) == 1 and rel.name in TEXTS:
            merge_text(src, dst, args.dry_run)
        elif not dst.exists():
            new += 1
            if not args.dry_run:
                shutil.copy2(src, dst)
        elif dst.read_bytes() == src.read_bytes():
            same += 1
        else:
            conflicts += 1
            print(f"  CONFLICT {rel}: laptop copy differs; incoming saved as {rel}.incoming")
            if not args.dry_run:
                shutil.copy2(src, dst.with_name(dst.name + ".incoming"))
    print(f"files: {new} new, {same} identical, {conflicts} conflicts" + ("  (dry run, nothing written)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
