"""
Benchmarks of saving and loading giglib tables in several containers (Zarr v3, kastore,
Arrow IPC, Parquet), with the same logical content (see gigformat.py). See README.md.

    python evaluation/storage/formats.py            # everything (about 30 minutes)
    python evaluation/storage/formats.py --quick    # small sizes only
"""

import argparse
import json
import pathlib
import resource
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent))  # evaluation/common.py
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import datasets  # noqa: E402
import gigformat as gf  # noqa: E402

RESULTS = HERE / "results"


def containers():
    return [
        gf.Zarr("dir", "none"),
        gf.Zarr("dir", "lz4"),
        gf.Zarr("dir", "zstd"),
        gf.Zarr("dir", "zstd-shuffle"),
        gf.Zarr("dir", "zstd", chunk=2**20),
        gf.Zarr("dir", "zstd", shard=True),
        gf.Zarr("zip", "zstd"),
        gf.Zarr("zip", "zstd", shard=True),
        gf.Kastore(),
        gf.ArrowIPC("none", memory_map=True),
        gf.ArrowIPC("none", memory_map=False),
        gf.ArrowIPC("lz4"),
        gf.ArrowIPC("zstd"),
        gf.Parquet("none"),
        gf.Parquet("snappy"),
        gf.Parquet("zstd"),
        gf.Parquet("zstd", row_group_size=2**16),
    ]


def timings(func, repeats):
    """Times of ``repeats`` calls, after an untimed call to warm up"""
    func()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        func()
        times.append(time.perf_counter() - start)
    return times


def summary(prefix, times):
    return {
        f"{prefix}_s": statistics.median(times),
        f"{prefix}_min_s": min(times),
        f"{prefix}_max_s": max(times),
    }


def maxrss_mb():
    # bytes on macOS, kilobytes on Linux
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def child_memory(args):
    """
    Run in a fresh process: the peak memory (max RSS) used to write or read the file,
    above that after loading the input (for writing) or importing the libraries
    """
    mode, index, path, source = args
    container = containers()[int(index)]
    import kastore  # noqa: F401
    import pyarrow
    import pyarrow.parquet  # noqa: F401
    import zarr  # noqa: F401

    if mode == "write":
        cols, attrs = gf.Kastore().read(source)
        before = maxrss_mb()
        container.write(path, cols, attrs)
    else:
        before = maxrss_mb()
        cols, _ = container.read(path)
        sum(len(a[-1:].tobytes()) for a in cols.values())  # touch the data
    print(json.dumps({"rss_before_mb": before, "peak_rss_mb": maxrss_mb()}))


def measure_memory(mode, index, path, source):
    out = subprocess.check_output(
        [sys.executable, __file__, "--child", mode, str(index), str(path), str(source)], text=True
    )
    result = json.loads(out.strip().splitlines()[-1])
    return result["peak_rss_mb"] - result["rss_before_mb"]


def per_dataset(name, tables, repeats):
    """Costs that don't depend on the container: making the columns, and the tables back"""
    row = {"dataset": name}
    row.update({f"num_{t}": len(getattr(tables, t)) for t in gf.TABLES})
    row.update(summary("to_columns", timings(lambda: gf.to_columns(tables), repeats)))
    cols, attrs = gf.to_columns(tables)
    row["raw_mb"] = gf.raw_bytes(cols) / 1e6
    meta = (cols["nodes/metadata"], cols["nodes/metadata_offset"], cols.get("nodes/metadata_null"))
    row.update(
        summary(
            "decode_node_metadata", timings(lambda: gf.decode_metadata(attrs["nodes/metadata_codec"], *meta), repeats)
        )
    )
    if len(tables.iedges) <= 2_000_000:
        row.update(summary("from_columns", timings(lambda: gf.from_columns(cols, attrs), repeats)))
        if not name.startswith("synthetic"):  # synthetic tables aren't valid GIGs
            row.update(summary("validate", timings(lambda: gf.from_columns(cols, attrs).validate(), repeats)))
            row["validate_s"] -= row["from_columns_s"]
    return row, cols, attrs


def per_container(container, index, cols, attrs, workdir, repeats, *, memory, source):
    path = workdir / f"{container.name}-{container.variant}"
    row = {"format": container.name, "variant": container.variant}
    row.update(summary("write", timings(lambda: container.write(path, cols, attrs), repeats)))
    size, files = gf.disk_usage(path)
    row.update({"size_mb": size / 1e6, "files": files, "compression_ratio": gf.raw_bytes(cols) / size})
    back, back_attrs = container.read(path)
    row["lossless"] = gf.same_columns(cols, back) and back_attrs == attrs
    del back
    row.update(summary("read_all", timings(lambda: container.read(path), repeats)))
    row.update(summary("read_column", timings(lambda: container.read(path, ["iedges/child"]), repeats)))
    n = len(cols["iedges/child"])
    rows = slice(n // 2, min(n, n // 2 + 1000))
    fixed = [f"iedges/{c}" for c in gf.FIXED["iedges"]]
    row.update(summary("read_1000_rows", timings(lambda: container.read(path, fixed, rows), repeats)))
    meta = ["nodes/metadata", "nodes/metadata_offset"] + (
        ["nodes/metadata_null"] if "nodes/metadata_null" in cols else []
    )
    row.update(summary("read_node_metadata", timings(lambda: container.read(path, meta), repeats)))
    if memory:
        row["write_peak_mb"] = measure_memory("write", index, path, source)
        row["read_peak_mb"] = measure_memory("read", index, path, source)
    return row


def batched_appends(num_rows, num_batches, workdir):
    """
    Save an iedge table as it grows, in ``num_batches`` batches (e.g. checkpoints of a
    simulation): the total time, and the time to save the last batch
    """
    import kastore
    import pyarrow as pa
    import pyarrow.parquet as pq
    import zarr
    from zarr.codecs import ZstdCodec

    cols, _ = gf.to_columns(datasets.synthetic(num_rows))
    names = list(gf.FIXED["iedges"])
    iedges = {c: cols[f"iedges/{c}"] for c in names}
    bounds = np.linspace(0, num_rows, num_batches + 1).astype(int)
    results = []

    def run(name, start, append, finish=None):
        state = start()
        last = None
        t0 = time.perf_counter()
        for i in range(num_batches):
            t1 = time.perf_counter()
            append(state, bounds[i], bounds[i + 1])
            last = time.perf_counter() - t1
        if finish is not None:
            finish(state)
        total = time.perf_counter() - t0
        results.append(
            {"method": name, "num_rows": num_rows, "num_batches": num_batches, "total_s": total, "last_batch_s": last}
        )

    for shard in (False, True):
        path = workdir / f"append-zarr-{shard}"

        def start(path=path, shard=shard):
            gf._remove(path)
            group = zarr.open_group(zarr.storage.LocalStore(path), mode="w", zarr_format=3)
            return {
                c: group.create_array(
                    c,
                    shape=(0,),
                    dtype=iedges[c].dtype,
                    chunks=(2**16,),
                    shards=(2**20,) if shard else None,
                    compressors=[ZstdCodec(level=3)],
                    fill_value=0,
                )
                for c in names
            }

        def append(arrays, a, b):
            for c in names:
                arrays[c].append(iedges[c][a:b])

        run("zarr-dir-zstd" + ("-sharded-1M" if shard else ""), start, append)

    path = workdir / "append.arrows"

    def start_ipc():
        schema = pa.schema([(c, pa.from_numpy_dtype(iedges[c].dtype)) for c in names])
        sink = pa.OSFile(str(path), "wb")
        return sink, pa.ipc.new_stream(sink, schema, options=pa.ipc.IpcWriteOptions(compression="zstd"))

    def append_ipc(state, a, b):
        state[1].write_batch(pa.record_batch([iedges[c][a:b] for c in names], names=names))
        state[0].flush()

    def finish_ipc(state):
        state[1].close()
        state[0].close()

    run("arrow-ipc-stream-zstd", start_ipc, append_ipc, finish_ipc)

    path_pq = workdir / "append.parquet"

    def start_pq():
        schema = pa.schema([(c, pa.from_numpy_dtype(iedges[c].dtype)) for c in names])
        return pq.ParquetWriter(str(path_pq), schema, compression="zstd")

    def append_pq(writer, a, b):
        writer.write_table(pa.table({c: iedges[c][a:b] for c in names}))

    # Note: a Parquet file can't be read until it is closed (the footer is at the end)
    run("parquet-zstd (unreadable until closed)", start_pq, append_pq, lambda w: w.close())

    path_kas = workdir / "append.kas"

    def append_kas(state, a, b):
        # kastore can't append: the whole file is written again
        kastore.dump({c: iedges[c][:b] for c in names}, path_kas)

    run("kastore (rewrite)", lambda: None, append_kas)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="small sizes only, one repeat")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workdir", default=None, help="where to write the files (default: results/tmp)")
    parser.add_argument("--child", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child_memory(args.child)
        return

    workdir = pathlib.Path(args.workdir or RESULTS / "tmp")
    workdir.mkdir(parents=True, exist_ok=True)
    repeats = 1 if args.quick else args.repeats
    sizes = [10_000, 100_000] if args.quick else [10_000, 100_000, 1_000_000, 10_000_000]
    cases = [
        (name, func) for name, func in datasets.REALISTIC.items() if not (args.quick and name == "two_chromosomes")
    ]
    cases += [(f"synthetic_{n}", lambda n=n: datasets.synthetic(n, metadata="small")) for n in sizes]
    if not args.quick:
        cases += [
            (f"synthetic_1000000_{m}_metadata", lambda m=m: datasets.synthetic(1_000_000, metadata=m))
            for m in ("none", "large")
        ]

    prov = common.provenance()
    import kastore
    import pyarrow
    import zarr

    prov.update(
        {
            "zarr": zarr.__version__,
            "pyarrow": pyarrow.__version__,
            "kastore": kastore.__version__,
            "numpy": np.__version__,
        }
    )
    dataset_rows, format_rows = [], []
    for name, func in cases:
        print(f"{name}: simulating", flush=True)
        tables = func()
        n = len(tables.iedges)
        reps = repeats if n < 5_000_000 else max(1, min(repeats, 2))
        drow, cols, attrs = per_dataset(name, tables, reps)
        dataset_rows.append({**drow, **prov})
        del tables
        memory = n >= 1_000_000 and not name.endswith("_metadata")
        source = workdir / f"source-{name}.kas"
        if memory:
            gf.Kastore().write(source, cols, attrs)
        for index, container in enumerate(containers()):
            print(f"  {container.name} {container.variant}", flush=True)
            row = per_container(container, index, cols, attrs, workdir, reps, memory=memory, source=source)
            format_rows.append({"dataset": name, "num_iedges": n, "raw_mb": gf.raw_bytes(cols) / 1e6, **row, **prov})
        with open(RESULTS / ("formats_quick.json" if args.quick else "formats.json"), "w") as f:
            json.dump({"datasets": dataset_rows, "formats": format_rows}, f, indent=1)

    print("batched appends", flush=True)
    appends = batched_appends(100_000 if args.quick else 1_000_000, 100, workdir)
    appends = [{**r, **prov} for r in appends]
    out = RESULTS / ("formats_quick.json" if args.quick else "formats.json")
    with open(out, "w") as f:
        json.dump({"datasets": dataset_rows, "formats": format_rows, "appends": appends}, f, indent=1)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
