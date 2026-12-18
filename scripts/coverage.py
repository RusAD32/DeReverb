#!/usr/bin/env python3
"""Summarize gcov line coverage of compiled DeReverb sources and inline headers."""
import argparse
import collections
import itertools
import json
from pathlib import Path
import subprocess


def ranges(numbers):
    for _, group in itertools.groupby(enumerate(numbers), key=lambda t: t[1] - t[0]):
        lines = [line for _, line in group]
        yield f"{lines[0]}-{lines[-1]}" if len(lines) > 1 else str(lines[0])


def report(build, missing):
    source = Path(__file__).resolve().parents[1] / "Source"
    notes = sorted(note for folder in ("Source", "Tests")
                   for note in (build / "CMakeFiles").glob(f"DeReverb*.dir/{folder}/*.gcno"))
    if not notes or not any(p.with_suffix(".gcda").exists() for p in notes):
        raise SystemExit("Build with -DDEREVERB_COVERAGE=ON and run CTest first.")
    counts = collections.defaultdict(collections.Counter)
    for note in notes:
        result = subprocess.run(["gcov", "-jt", note], check=True, stdout=subprocess.PIPE)
        data = json.loads(result.stdout)
        for record in data["files"]:
            path = (Path(data["current_working_directory"]) / record["file"]).resolve()
            if not path.is_relative_to(source):
                continue
            # A header line may be reported by multiple translation units.
            for line in record["lines"]:
                counts[path.relative_to(source)][line["line_number"]] += line["count"]
    if not counts:
        raise SystemExit("No DeReverb sources found in coverage data.")
    total = hit = 0
    for path, lines in sorted(counts.items()):
        missed = sorted(line for line, count in lines.items() if not count)
        covered = len(lines) - len(missed)
        hit += covered
        total += len(lines)
        print(f"{str(path):30} {covered:4}/{len(lines):4} {covered / len(lines):6.1%}")
        if missing and missed:
            print("  " + ", ".join(ranges(missed)))
    print(f"{'Total':30} {hit:4}/{total:4} {hit / total:6.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--missing", action="store_true", help="Show uncovered line numbers")
    args = parser.parse_args()
    report(args.build, args.missing)
