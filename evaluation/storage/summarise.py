"""
Print Markdown tables summarising the results in results/ (as in README.md and the
GitHub issue).

    python evaluation/storage/summarise.py
"""

import json
import pathlib

RESULTS = pathlib.Path(__file__).parent / "results"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join(lines)


def fmt(x, digits=3):
    if x is None or x == "":
        return ""
    if isinstance(x, bool):
        return "yes" if x else "**no**"
    if isinstance(x, float):
        return f"{x:.{digits}g}"
    return str(x)


def rust_in_memory(n=1_000_000):
    rows = [json.loads(line) for line in open(RESULTS / "rust_in_memory.jsonl")]
    out = {}
    for r in rows:
        if r["n"] == n:
            out[(r["group"], r["op"], r["layout"])] = r
    return out


def in_memory_section():
    rust = rust_in_memory()
    py = json.load(open(RESULTS / "in_memory.json"))
    pyr = {(r["op"], r["layout"]): r for r in py["results"] if r["n"] == 1_000_000}

    def ns(d, key):
        r = d.get(key)
        return fmt(r["ns_per_item"]) if r else ""

    ops = [
        ("Add a row (storage grows)", "add_row_grow"),
        ("Add a row (preallocated)", "add_row_prealloc"),
        ("Add rows in bulk (100 batches, from empty)", "add_rows_bulk"),
        ("Scan two columns (sum of spans)", "scan_span_sum"),
        ("Filter one column (parent == x)", "filter_parent"),
        ("Read a whole row, at random", "random_row_reads"),
        ("Sort (chromosome, child, left)", "sort"),
    ]
    rows = []
    for label, op in ops:
        rows.append(
            [
                label,
                ns(rust, ("iedges", op, "aos")),
                ns(rust, ("iedges", op, "soa")),
                ns(rust, ("iedges", op, "arrow_builder" if op.startswith("add") else "arrow_array")),
                ns(pyr, (op, "numpy_aos")) if op != "add_rows_bulk" else ns(pyr, (op, "numpy_aos_concatenate_once")),
                ns(pyr, (op, "numpy_soa")) if op != "add_rows_bulk" else ns(pyr, (op, "numpy_soa_concatenate_each")),
                ns(pyr, (op, "giglib")),
            ]
        )

    def grown(d, prealloc, grow):
        return f"{fmt(d[prealloc]['bytes_per_row'])} / {fmt(d[grow]['bytes_per_row'])}"

    mem = ["Bytes per row (preallocated / grown)"]
    mem += [
        grown(rust, ("iedges", "add_row_prealloc", k), ("iedges", "add_row_grow", k))
        for k in ("aos", "soa", "arrow_builder")
    ]
    mem += [grown(pyr, ("add_row_prealloc", k), ("add_row_grow", k)) for k in ("numpy_aos", "numpy_soa", "giglib")]
    rows.append(mem)
    print("### In memory: iedge table, 1M rows (ns per row; median)\n")
    print(table(["Operation", "Rust AoS", "Rust SoA", "Rust Arrow", "numpy AoS", "numpy SoA", "giglib now"], rows))
    v, a = pyr[("add_row_then_validate", "giglib")], pyr[("add_row_without_validate", "giglib")]
    validate = v["ns_per_item"] - a["ns_per_item"]
    print(f"\ngiglib add_row + validate(): {fmt(v['ns_per_item'])} ns/row, of which validate() {fmt(validate)} ns/row")
    print(f"Stale view check: {py['stale_view']}\n")

    rust_meta = {
        (r["op"], r["layout"]): r
        for r in map(json.loads, open(RESULTS / "rust_in_memory.jsonl"))
        if r["group"] == "metadata" and r["n"] == 1_000_000
    }
    py_meta = {(r["op"], r["layout"]): r for r in py["results"] if r["n"] == 1_000_000}

    def cost(r):
        return f"{fmt(r['ns_per_item'])} ({fmt(r['bytes_per_row'])} B)"

    rows = []
    for size in ("empty", "small", "large"):
        rows.append(
            [
                size,
                fmt(rust_meta[("encode_json", size)]["ns_per_item"]),
                *(cost(rust_meta[("add_row", f"{k}_{size}")]) for k in ("packed", "vec_per_row", "arrow_large_binary")),
                fmt(py_meta[("encode_json", size)]["ns_per_item"]),
                *(cost(py_meta[("add_row", f"{k}_{size}")]) for k in ("python_objects", "packed_bytes")),
            ]
        )
    print("### In memory: row metadata, 1M rows (ns per row, and bytes per row)\n")
    print(
        table(
            [
                "Metadata",
                "Rust: encode JSON",
                "Rust: packed + offsets",
                "Rust: Vec per row",
                "Rust: Arrow builder",
                "Python: encode JSON",
                "Python: objects (now)",
                "Python: packed + offsets",
            ],
            rows,
        )
    )
    print()


def formats_section(dataset):
    d = json.load(open(RESULTS / "formats.json"))
    rows = []
    for r in d["formats"]:
        if r["dataset"] != dataset:
            continue
        raw = r["raw_mb"]
        rows.append(
            [
                f"{r['format']} {r['variant']}",
                fmt(r["size_mb"]),
                fmt(r["compression_ratio"], 2),
                r["files"],
                f"{fmt(r['write_s'])} ({fmt(raw / r['write_s'])})",
                f"{fmt(r['read_all_s'])} ({fmt(raw / r['read_all_s'])})",
                fmt(r["read_column_s"]),
                fmt(r["read_1000_rows_s"]),
                fmt(r["read_node_metadata_s"]),
                fmt(r.get("write_peak_mb")),
                fmt(r.get("read_peak_mb")),
                fmt(r["lossless"]),
            ]
        )
    info = next(x for x in d["datasets"] if x["dataset"] == dataset)
    counts = ", ".join(f"{info[f'num_{t}']:,} {t}" for t in ("nodes", "iedges", "individuals", "mutations"))
    print(f"### Files: `{dataset}` ({counts}; {fmt(info['raw_mb'])} MB of columns)\n")
    print(
        table(
            [
                "Format",
                "MB",
                "Ratio",
                "Files",
                "Write s (MB/s)",
                "Read all s (MB/s)",
                "Read 1 column s",
                "Read 1000 rows s",
                "Read node metadata s",
                "Write peak MB (above the input)",
                "Read peak MB (with the data)",
                "Lossless",
            ],
            rows,
        )
    )
    extra = [
        f"to columns {fmt(info['to_columns_s'])} s",
        f"decode node metadata {fmt(info['decode_node_metadata_s'])} s",
    ]
    if "from_columns_s" in info:
        extra.append(f"build Tables {fmt(info['from_columns_s'])} s")
    if "validate_s" in info:
        extra.append(f"validate {fmt(info['validate_s'])} s")
    print("\nIndependent of the format: " + ", ".join(extra) + "\n")


def appends_section():
    d = json.load(open(RESULTS / "formats.json"))
    rows = [[r["method"], fmt(r["total_s"]), fmt(r["last_batch_s"])] for r in d["appends"]]
    n = d["appends"][0]["num_rows"]
    print(f"### Saving a growing iedge table in 100 batches ({n:,} rows in all)\n")
    print(table(["Method", "Total s", "Last batch s"], rows))
    print()


def datasets_section():
    d = json.load(open(RESULTS / "formats.json"))
    rows = []
    for info in d["datasets"]:
        rows.append(
            [
                info["dataset"],
                *(f"{info[f'num_{t}']:,}" for t in ("nodes", "iedges", "individuals", "mutations")),
                fmt(info["raw_mb"]),
                fmt(info["to_columns_s"]),
                fmt(info.get("from_columns_s")),
                fmt(info.get("validate_s")),
            ]
        )
    print("### Datasets, and costs independent of the format\n")
    print(
        table(
            [
                "Dataset",
                "Nodes",
                "Iedges",
                "Individuals",
                "Mutations",
                "Raw MB",
                "To columns s",
                "Build Tables s",
                "Validate s",
            ],
            rows,
        )
    )
    print()


def interop_section():
    d = json.load(open(RESULTS / "interop.json"))
    rows = [
        [
            r["dataset"],
            r["source"],
            fmt(r["raw_mb"]),
            fmt(r["python_read_s"]),
            fmt(r["rust_read_s"]),
            fmt(r["rust_checksums_match"]),
            fmt(r["python_reads_rust_identical"]),
            fmt(r["python_reads_rust_sharded_identical"]),
        ]
        for r in d["results"]
    ]
    print("### Zarr v3 interoperability: zarr-python and zarrs (Rust)\n")
    print(
        table(
            [
                "Dataset",
                "Written by Python as",
                "Raw MB",
                "Python read s",
                "Rust read s",
                "Rust reads Python's",
                "Python reads Rust's",
                "...sharded",
            ],
            rows,
        )
    )
    print()


if __name__ == "__main__":
    in_memory_section()
    datasets_section()
    for dataset in ("indels", "synthetic_10000000"):
        formats_section(dataset)
    appends_section()
    interop_section()
