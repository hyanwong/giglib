"""
Compare the performance of several versions (commits) of giglib, by running the evaluation
cases of this checkout on each, one at a time, interleaved over several rounds (alternating
the order), as recommended in README.md.

Each commit is checked out in a worktree next to this checkout (named giglib-eval-<commit>,
and reused if it exists), and this evaluation folder is copied into it as an untracked folder
(evaluation_versions), so that the runs measure that commit's giglib without being marked
"-dirty". The cases must run on every commit given (see README.md). Results go to
results/versions/<commit>.csv (all rounds), and compare.py compares each commit with the one
before.

Usage: python evaluation/compare_versions.py COMMIT [COMMIT ...] [--cases CASE ...]
       [--rounds N] [--large | --quick]
e.g.: python evaluation/compare_versions.py fe796c8 ff9babd 095dcb5 main
      --cases genome_length population_size --rounds 2 --large
"""

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def short_sha_in(directory, commit):
    return subprocess.check_output(["git", "rev-parse", "--short", commit], cwd=directory, text=True).strip()


def short_sha(commit):
    return short_sha_in(REPO, commit)


def prepare(sha):
    """A worktree of the commit, with this evaluation folder copied in"""
    worktree = REPO.parent / f"giglib-eval-{sha}"
    if not worktree.exists():
        subprocess.check_call(["git", "worktree", "add", "--detach", str(worktree), sha], cwd=REPO)
    # A worktree that was reused must still be the commit, unchanged, or the results would be wrong
    head = short_sha_in(worktree, "HEAD")
    changed = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=worktree, text=True)
    if head != sha or changed:
        raise ValueError(f"{worktree} isn't an unchanged checkout of {sha}: move or remove it, then run again")
    copy = worktree / "evaluation_versions"
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(HERE, copy, ignore=shutil.ignore_patterns("results", "__pycache__"))
    return copy


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("commits", nargs="+", help="The commits to compare, oldest first")
    parser.add_argument("--cases", nargs="+", help="The cases to run (default: all)")
    parser.add_argument("--rounds", type=int, default=2, help="Rounds of interleaved runs (default 2)")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--large", action="store_true", help="Also run the large sizes")
    size.add_argument("--quick", action="store_true", help="Only the quick sizes, to check that the cases run")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")

    shas = [short_sha(commit) for commit in args.commits]
    copies = {sha: prepare(sha) for sha in shas}
    options = ["--repeats", "1"]
    if args.cases:
        options += ["--cases", *args.cases]
    if args.large:
        options.append("--large")
    if args.quick:
        options.append("--quick")
    for r in range(args.rounds):
        for sha in shas if r % 2 == 0 else shas[::-1]:
            print(f"== round {r + 1}, {sha}", flush=True)
            output = f"versions_{sha}_round{r + 1}.csv"
            subprocess.check_call([sys.executable, str(copies[sha] / "performance.py"), *options, "--output", output])

    # All the rounds of each commit in one file, then each commit compared with the one before
    outputs = HERE / "results" / "versions"
    outputs.mkdir(parents=True, exist_ok=True)
    for sha in shas:
        rows = []
        for r in range(args.rounds):
            with open(copies[sha] / "results" / f"versions_{sha}_round{r + 1}.csv") as f:
                rows.extend(csv.DictReader(f))
        fields = list(dict.fromkeys(field for row in rows for field in row))
        with open(outputs / f"{sha}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    for base, new in zip(shas, shas[1:]):
        print(f"\n== {base} -> {new}", flush=True)
        subprocess.check_call(
            [sys.executable, str(HERE / "compare.py"), str(outputs / f"{base}.csv"), str(outputs / f"{new}.csv")]
        )


if __name__ == "__main__":
    main()
