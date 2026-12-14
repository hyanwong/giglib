"""
Zarr v3 interoperability between Python (zarr-python) and Rust (zarrs): Rust reads stores
written by Python (and its checksums of the raw bytes are compared with Python's), Rust
copies them into new stores (plain and sharded), and Python reads those back and checks
they are identical. Also compares the time each takes to read a whole store.

Needs the Rust binaries: (cd evaluation/storage/rust && cargo build --release)

    python evaluation/storage/interop.py [--quick] [--target-dir DIR]
"""

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import datasets  # noqa: E402
import gigformat as gf  # noqa: E402

RESULTS = HERE / "results"


def fnv1a(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--target-dir", default=os.environ.get("CARGO_TARGET_DIR", HERE / "rust" / "target"))
    parser.add_argument("--workdir", default=RESULTS / "tmp")
    args = parser.parse_args()
    binary = pathlib.Path(args.target_dir) / "release" / "zarr_interop"
    workdir = pathlib.Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    cases = {"rearrangements": datasets.rearrangements, "indels": datasets.indels}
    for n in [100_000] if args.quick else [100_000, 1_000_000, 10_000_000]:
        cases[f"synthetic_{n}"] = lambda n=n: datasets.synthetic(n, metadata="small")
    results = []
    for name, func in cases.items():
        print(name, flush=True)
        cols, attrs = gf.to_columns(func())
        for container in [gf.Zarr("dir", "zstd"), gf.Zarr("dir", "zstd", shard=True), gf.Zarr("dir", "none")]:
            src = workdir / f"interop-{name}-{container.variant}"
            container.write(src, cols, attrs)
            rust_read = [json.loads(subprocess.check_output([binary, "read", src], text=True)) for _ in range(5)]
            python_read = []
            for _ in range(5):
                start = time.perf_counter()
                container.read(src)
                python_read.append(time.perf_counter() - start)
            # Checksums of the raw bytes of a few columns (the Python ones are slow to compute)
            check = ["iedges/child", "nodes/metadata", "mutations/derived_state"]
            if len(cols["iedges/child"]) > 1_000_000:
                check = ["mutations/chromosome"]
            checksums_match = all(rust_read[0]["checksums"]["/" + c] == fnv1a(cols[c].tobytes()) for c in check)
            row = {
                "dataset": name,
                "source": f"python {container.variant}",
                "raw_mb": gf.raw_bytes(cols) / 1e6,
                "rust_read_s": statistics.median(r["read_s"] for r in rust_read),
                "python_read_s": statistics.median(python_read),
                "rust_checksums_match": checksums_match,
                "rust_read_format_name": rust_read[0]["format_name"],
            }
            for sharded in (False, True):
                dst = workdir / f"interop-{name}-{container.variant}-rust{'-sharded' if sharded else ''}"
                gf._remove(dst)
                command = [binary, "copy", src, dst] + (["--sharded"] if sharded else [])
                copy = json.loads(subprocess.check_output(command, text=True))
                back, back_attrs = gf.Zarr().read(dst)
                key = "rust_sharded" if sharded else "rust"
                row[f"{key}_write_s"] = copy["copy_s"]
                row[f"python_reads_{key}_identical"] = gf.same_columns(cols, back) and back_attrs == attrs
            results.append(row)
            print(row, flush=True)
    out = RESULTS / ("interop_quick.json" if args.quick else "interop.json")
    with open(out, "w") as f:
        json.dump({"provenance": common.provenance(), "results": results}, f, indent=1)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
