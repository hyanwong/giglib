"""
In-memory layouts for a growable iedge table, in Python: giglib's tables as they are (a
numpy structured array, i.e. an array of structs, AoS), a bare structured array, and a
numpy struct of arrays (SoA). Compare with the Rust layouts (rust/src/bin/inmem.rs), which
show the cost without Python. See README.md.

    python evaluation/storage/in_memory.py [--quick]
"""

import argparse
import json
import pathlib
import statistics
import sys
import time
import tracemalloc

import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import datasets  # noqa: E402

import giglib  # noqa: E402

RESULTS = HERE / "results"
COLUMNS = [
    "child",
    "parent",
    "child_left",
    "child_right",
    "parent_left",
    "parent_right",
    "child_chromosome",
    "parent_chromosome",
    "edge",
]


def timings(func, repeats):
    func()
    out = []
    for _ in range(repeats):
        start = time.perf_counter()
        func()
        out.append(time.perf_counter() - start)
    return out


def row(op, layout, n, per, times, **extra):
    med = statistics.median(times)
    return {
        "op": op,
        "layout": layout,
        "n": n,
        "median_s": med,
        "min_s": min(times),
        "max_s": max(times),
        "ns_per_item": med * 1e9 / per,
        **extra,
    }


def valid_chain(n):
    """Tables with n + 1 nodes, for n iedges that make a valid GIG: node i+1 is the parent of node i"""
    tables = giglib.Tables()
    nodes = np.zeros(n + 1, dtype=tables.nodes._datastore.dtype)
    nodes["time"] = np.arange(n + 1)
    nodes["individual"] = -1
    tables.nodes._append_rows(nodes, [[None] for _ in range(n + 1)])
    return tables


def iedge_values(n):
    tables = datasets.synthetic(n)
    data = tables.iedges._data
    return [tuple(r) for r in data[COLUMNS].tolist()], data


def bench_iedges(n, repeats):
    out = []
    values, structured = iedge_values(n)
    dtype = structured.dtype

    # Adding rows one at a time
    def giglib_add(prealloc):
        def f():
            iedges = giglib.Tables(initial_sizes={"iedges": n} if prealloc else None).iedges
            add = iedges.add_row
            for c, p, cl, cr, pl, pr, cc, pc, e in values:
                add(
                    c,
                    p,
                    child_left=cl,
                    child_right=cr,
                    parent_left=pl,
                    parent_right=pr,
                    child_chromosome=cc,
                    parent_chromosome=pc,
                    edge=e,
                )
            return iedges

        return f

    for prealloc in (False, True):
        suffix = "prealloc" if prealloc else "grow"
        f = giglib_add(prealloc)
        t = timings(f, repeats)
        table = f()
        out.append(row(f"add_row_{suffix}", "giglib", n, n, t, bytes_per_row=table._datastore.nbytes / n))

    def aos_add(prealloc):
        def f():
            store = np.empty(n if prealloc else 64, dtype=dtype)
            for i, v in enumerate(values):
                if i == len(store):
                    bigger = np.empty(2 * len(store) + 1, dtype=dtype)
                    bigger[:i] = store
                    store = bigger
                store[i] = v
            return store

        return f

    def soa_add(prealloc):
        def f():
            size = n if prealloc else 64
            cols = [np.empty(size, dtype=dtype[c]) for c in COLUMNS]
            for i, v in enumerate(values):
                if i == len(cols[0]):
                    cols = [np.concatenate([c, np.empty(len(c) + 1, dtype=c.dtype)]) for c in cols]
                for col, x in zip(cols, v):
                    col[i] = x
            return cols

        return f

    def lists_add():
        cols = [[] for _ in COLUMNS]
        appends = [c.append for c in cols]
        for v in values:
            for a, x in zip(appends, v):
                a(x)
        return cols

    for prealloc in (False, True):
        suffix = "prealloc" if prealloc else "grow"
        f = aos_add(prealloc)
        out.append(row(f"add_row_{suffix}", "numpy_aos", n, n, timings(f, repeats), bytes_per_row=f().nbytes / n))
        f = soa_add(prealloc)
        out.append(
            row(
                f"add_row_{suffix}",
                "numpy_soa",
                n,
                n,
                timings(f, repeats),
                bytes_per_row=sum(c.nbytes for c in f()) / n,
            )
        )
    out.append(row("add_row_grow", "python_lists", n, n, timings(lists_add, repeats)))

    # Validation of rows added one at a time, in a valid GIG (a chain of nodes), as giglib
    # does it now: raw add_row, then validate() once
    def add_and_validate():
        tables = valid_chain(n)
        add = tables.iedges.add_row
        for i in reversed(range(n)):  # sorted by child time, descending
            add(i, i + 1, child_right=100)
        tables.validate()

    def add_only():
        tables = valid_chain(n)
        add = tables.iedges.add_row
        for i in reversed(range(n)):  # sorted by child time, descending
            add(i, i + 1, child_right=100)

    t_valid = timings(add_and_validate, repeats)
    t_add = timings(add_only, repeats)
    out.append(row("add_row_then_validate", "giglib", n, n, t_valid))
    out.append(row("add_row_without_validate", "giglib", n, n, t_add))

    # Adding many rows at once, in 100 batches
    batch = max(1, n // 100)
    struct_batch = structured[:batch].copy()
    soa_batch = [np.ascontiguousarray(struct_batch[c]) for c in COLUMNS]

    def giglib_bulk():
        iedges = giglib.Tables().iedges
        for _ in range(100):
            iedges._append_rows(struct_batch)

    def aos_bulk():
        store = np.empty(0, dtype=dtype)
        parts = []
        for _ in range(100):
            parts.append(struct_batch)
        store = np.concatenate([store, *parts])
        return store

    def soa_bulk():
        cols = [np.empty(0, dtype=c.dtype) for c in soa_batch]
        for _ in range(100):
            cols = [np.concatenate([c, b]) for c, b in zip(cols, soa_batch)]
        return cols

    out.append(row("add_rows_bulk", "giglib", n, 100 * batch, timings(giglib_bulk, repeats)))
    out.append(row("add_rows_bulk", "numpy_aos_concatenate_once", n, 100 * batch, timings(aos_bulk, repeats)))
    out.append(row("add_rows_bulk", "numpy_soa_concatenate_each", n, 100 * batch, timings(soa_bulk, repeats)))

    # Reading
    aos = structured.copy()
    soa = {c: np.ascontiguousarray(aos[c]) for c in COLUMNS}
    out.append(
        row(
            "column_view",
            "numpy_aos",
            n,
            1,
            timings(lambda: aos["child"], repeats),
            contiguous=bool(aos["child"].flags.c_contiguous),
        )
    )
    out.append(row("column_view", "numpy_soa", n, 1, timings(lambda: soa["child"], repeats), contiguous=True))
    out.append(
        row("column_contiguous_copy", "numpy_aos", n, n, timings(lambda: np.ascontiguousarray(aos["child"]), repeats))
    )
    out.append(
        row(
            "scan_span_sum", "numpy_aos", n, n, timings(lambda: (aos["child_right"] - aos["child_left"]).sum(), repeats)
        )
    )
    out.append(
        row(
            "scan_span_sum", "numpy_soa", n, n, timings(lambda: (soa["child_right"] - soa["child_left"]).sum(), repeats)
        )
    )
    target = int(aos["parent"][n // 2])
    out.append(
        row("filter_parent", "numpy_aos", n, n, timings(lambda: np.flatnonzero(aos["parent"] == target), repeats))
    )
    out.append(
        row("filter_parent", "numpy_soa", n, n, timings(lambda: np.flatnonzero(soa["parent"] == target), repeats))
    )

    rng = np.random.default_rng(1)
    ids = rng.integers(0, n, 100_000).tolist()
    tables = giglib.Tables()
    tables.iedges._append_rows(structured)
    iedges = tables.iedges
    out.append(row("random_row_reads", "giglib", n, len(ids), timings(lambda: [iedges[i] for i in ids], repeats)))
    out.append(
        row("random_row_reads", "numpy_aos", n, len(ids), timings(lambda: [aos[i].tolist() for i in ids], repeats))
    )
    cols = [soa[c] for c in COLUMNS]
    out.append(
        row(
            "random_row_reads",
            "numpy_soa",
            n,
            len(ids),
            timings(lambda: [tuple(c[i] for c in cols) for i in ids], repeats),
        )
    )
    out.append(
        row(
            "random_row_reads_vectorised",
            "numpy_soa",
            n,
            len(ids),
            timings(lambda: [soa[c][ids] for c in COLUMNS], repeats),
        )
    )

    perm = rng.permutation(n)
    aos_shuffled = aos[perm]
    soa_shuffled = {c: soa[c][perm] for c in COLUMNS}

    def sort_aos():
        order = np.lexsort((aos_shuffled["child_left"], aos_shuffled["child"], aos_shuffled["child_chromosome"]))
        return aos_shuffled[order]

    def sort_soa():
        s = soa_shuffled
        order = np.lexsort((s["child_left"], s["child"], s["child_chromosome"]))
        return {c: s[c][order] for c in COLUMNS}

    out.append(row("sort", "numpy_aos", n, n, timings(sort_aos, repeats)))
    out.append(row("sort", "numpy_soa", n, n, timings(sort_soa, repeats)))
    return out


def bench_metadata(n, repeats):
    """Node metadata: Python objects in a list (as now) vs JSON packed as bytes + offsets"""
    out = []
    makers = {
        "empty": lambda i: None,
        "small": lambda i: {"events": {"crossover": [i, i + 3]}},
        "large": lambda i: {"origin": "x" * 1000 + str(i), "id": i},  # a distinct str in each row
    }
    for size, make in makers.items():
        values = [make(i) for i in range(n)]

        def encode(values=values):
            return [b"" if v is None else json.dumps(v, separators=(",", ":")).encode() for v in values]

        encoded = encode()
        out.append(row("encode_json", size, n, n, timings(encode, repeats)))

        def store_objects(values=values):
            lst = []
            for v in values:
                lst.append([v])
            return lst

        def store_packed(encoded=encoded):
            data = bytearray()
            offsets = [0]
            for e in encoded:
                data += e
                offsets.append(len(data))
            return data, np.array(offsets, dtype=np.uint64)

        out.append(
            row(
                "add_row",
                f"python_objects_{size}",
                n,
                n,
                timings(store_objects, repeats),
                bytes_per_row=traced(lambda make=make: [[make(i)] for i in range(n)]) / n,
            )
        )
        out.append(
            row(
                "add_row",
                f"packed_bytes_{size}",
                n,
                n,
                timings(store_packed, repeats),
                bytes_per_row=traced(store_packed) / n,
            )
        )
    return out


def traced(func):
    """Bytes allocated (and still held) by what func returns"""
    tracemalloc.start()
    result = func()
    size, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del result
    return size


def stale_view_demo():
    """
    A column of a giglib table is a view of its storage array: when the table grows past
    its capacity, the storage is replaced, so an earlier view no longer sees the table
    (numpy keeps the old array alive, so this is safe, but stale). A Rust core handing out
    numpy views of a Vec would have the same problem, but a dangling pointer instead,
    unless the views keep the memory alive (see README.md).
    """
    tables = giglib.Tables(initial_sizes={"iedges": 1})
    tables.iedges.add_row(0, 1)
    child = tables.iedges.child
    before = child.base is not None
    tables.iedges.add_row(2, 3)  # grows the storage
    tables.iedges._data["child"][0] = 7  # an internal edit, as table code does
    return {"view_shares_memory_before": before, "view_sees_edit_after_growth": bool(child[0] == 7)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    sizes = [10_000, 100_000] if args.quick else [10_000, 100_000, 1_000_000]
    repeats = 1 if args.quick else 5
    results = []
    for n in sizes:
        print(n, flush=True)
        results += bench_iedges(n, repeats if n < 1_000_000 else 3)
        results += bench_metadata(n, repeats if n < 1_000_000 else 3)
    prov = common.provenance()
    prov["numpy"] = np.__version__
    out = RESULTS / ("in_memory_quick.json" if args.quick else "in_memory.json")
    with open(out, "w") as f:
        json.dump({"provenance": prov, "stale_view": stale_view_demo(), "results": results}, f, indent=1)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
