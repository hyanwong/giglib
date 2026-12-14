//! In-memory layouts for a growable iedge table, in Rust: an array of structs (AoS),
//! a struct of arrays (SoA), and Arrow builders, with giglib's column types. Also ragged
//! metadata (packed bytes plus offsets, a Vec per row, and an Arrow binary builder), with
//! the cost of encoding it as JSON measured separately. Prints one JSON object per line.
//!
//!     cargo run --release --bin inmem [--quick]

use std::hint::black_box;
use std::time::Instant;

use arrow_array::builder::{ArrayBuilder, Int16Builder, Int64Builder, LargeBinaryBuilder};
use arrow_array::{Array, Int16Array, Int64Array};

const SIZES: [usize; 4] = [10_000, 100_000, 1_000_000, 10_000_000];

/// One iedge. `repr(C)` gives 60 bytes of fields, padded to 64 (numpy's structured
/// array in giglib is packed, at 60 bytes per row).
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct IEdge {
    child: i64,
    parent: i64,
    child_left: i64,
    child_right: i64,
    parent_left: i64,
    parent_right: i64,
    edge: i64,
    child_chromosome: i16,
    parent_chromosome: i16,
}

#[derive(Default)]
struct SoA {
    child: Vec<i64>,
    parent: Vec<i64>,
    child_left: Vec<i64>,
    child_right: Vec<i64>,
    parent_left: Vec<i64>,
    parent_right: Vec<i64>,
    edge: Vec<i64>,
    child_chromosome: Vec<i16>,
    parent_chromosome: Vec<i16>,
}

impl SoA {
    fn with_capacity(n: usize) -> Self {
        SoA {
            child: Vec::with_capacity(n),
            parent: Vec::with_capacity(n),
            child_left: Vec::with_capacity(n),
            child_right: Vec::with_capacity(n),
            parent_left: Vec::with_capacity(n),
            parent_right: Vec::with_capacity(n),
            edge: Vec::with_capacity(n),
            child_chromosome: Vec::with_capacity(n),
            parent_chromosome: Vec::with_capacity(n),
        }
    }
    #[inline]
    fn push(&mut self, e: &IEdge) {
        self.child.push(e.child);
        self.parent.push(e.parent);
        self.child_left.push(e.child_left);
        self.child_right.push(e.child_right);
        self.parent_left.push(e.parent_left);
        self.parent_right.push(e.parent_right);
        self.edge.push(e.edge);
        self.child_chromosome.push(e.child_chromosome);
        self.parent_chromosome.push(e.parent_chromosome);
    }
    fn extend(&mut self, other: &SoA) {
        self.child.extend_from_slice(&other.child);
        self.parent.extend_from_slice(&other.parent);
        self.child_left.extend_from_slice(&other.child_left);
        self.child_right.extend_from_slice(&other.child_right);
        self.parent_left.extend_from_slice(&other.parent_left);
        self.parent_right.extend_from_slice(&other.parent_right);
        self.edge.extend_from_slice(&other.edge);
        self.child_chromosome.extend_from_slice(&other.child_chromosome);
        self.parent_chromosome.extend_from_slice(&other.parent_chromosome);
    }
    fn row(&self, i: usize) -> IEdge {
        IEdge {
            child: self.child[i],
            parent: self.parent[i],
            child_left: self.child_left[i],
            child_right: self.child_right[i],
            parent_left: self.parent_left[i],
            parent_right: self.parent_right[i],
            edge: self.edge[i],
            child_chromosome: self.child_chromosome[i],
            parent_chromosome: self.parent_chromosome[i],
        }
    }
    fn take(&self, perm: &[u32]) -> SoA {
        fn g<T: Copy>(v: &[T], perm: &[u32]) -> Vec<T> {
            perm.iter().map(|&i| v[i as usize]).collect()
        }
        SoA {
            child: g(&self.child, perm),
            parent: g(&self.parent, perm),
            child_left: g(&self.child_left, perm),
            child_right: g(&self.child_right, perm),
            parent_left: g(&self.parent_left, perm),
            parent_right: g(&self.parent_right, perm),
            edge: g(&self.edge, perm),
            child_chromosome: g(&self.child_chromosome, perm),
            parent_chromosome: g(&self.parent_chromosome, perm),
        }
    }
    fn capacity_bytes(&self) -> usize {
        8 * (self.child.capacity()
            + self.parent.capacity()
            + self.child_left.capacity()
            + self.child_right.capacity()
            + self.parent_left.capacity()
            + self.parent_right.capacity()
            + self.edge.capacity())
            + 2 * (self.child_chromosome.capacity() + self.parent_chromosome.capacity())
    }
}

struct Builders {
    i64s: [Int64Builder; 7],
    i16s: [Int16Builder; 2],
}

impl Builders {
    fn with_capacity(n: usize) -> Self {
        Builders {
            i64s: std::array::from_fn(|_| Int64Builder::with_capacity(n)),
            i16s: std::array::from_fn(|_| Int16Builder::with_capacity(n)),
        }
    }
    #[inline]
    fn push(&mut self, e: &IEdge) {
        self.i64s[0].append_value(e.child);
        self.i64s[1].append_value(e.parent);
        self.i64s[2].append_value(e.child_left);
        self.i64s[3].append_value(e.child_right);
        self.i64s[4].append_value(e.parent_left);
        self.i64s[5].append_value(e.parent_right);
        self.i64s[6].append_value(e.edge);
        self.i16s[0].append_value(e.child_chromosome);
        self.i16s[1].append_value(e.parent_chromosome);
    }
    fn extend(&mut self, other: &SoA) {
        self.i64s[0].append_slice(&other.child);
        self.i64s[1].append_slice(&other.parent);
        self.i64s[2].append_slice(&other.child_left);
        self.i64s[3].append_slice(&other.child_right);
        self.i64s[4].append_slice(&other.parent_left);
        self.i64s[5].append_slice(&other.parent_right);
        self.i64s[6].append_slice(&other.edge);
        self.i16s[0].append_slice(&other.child_chromosome);
        self.i16s[1].append_slice(&other.parent_chromosome);
    }
    fn capacity_bytes(&self) -> usize {
        self.i64s.iter().map(|b| 8 * b.capacity()).sum::<usize>() + self.i16s.iter().map(|b| 2 * b.capacity()).sum::<usize>()
    }
    fn finish(&mut self) -> (Vec<Int64Array>, Vec<Int16Array>) {
        (self.i64s.iter_mut().map(|b| b.finish()).collect(), self.i16s.iter_mut().map(|b| b.finish()).collect())
    }
}

/// Plausible values, as in datasets.synthetic(): sorted children, short intervals,
/// a few shifted or inverted ones, two chromosomes
fn make_rows(n: usize) -> Vec<IEdge> {
    let mut state = 0x9E3779B97F4A7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let num_nodes = (n / 2).max(2) as u64;
    let mut rows: Vec<IEdge> = (0..n)
        .map(|_| {
            let child = (next() % (num_nodes / 2).max(1)) as i64;
            let left = (next() % 10_000_000) as i64;
            let span = 1 + (next() % 20_000) as i64;
            let shift = if next() % 20 == 0 { (next() % 200) as i64 - 100 } else { 0 };
            let inverted = next() % 100 == 0;
            let chrom = (next() % 2) as i16;
            IEdge {
                child,
                parent: child + 1 + (next() % (num_nodes / 2).max(1)) as i64,
                child_left: left,
                child_right: left + span,
                parent_left: if inverted { left + span + shift } else { left + shift },
                parent_right: if inverted { left + shift } else { left + span + shift },
                edge: -1,
                child_chromosome: chrom,
                parent_chromosome: chrom,
            }
        })
        .collect();
    rows.sort_by_key(|e| e.child);
    rows
}

fn time<F: FnMut() -> R, R>(repeats: usize, mut f: F) -> (f64, f64, f64) {
    black_box(f()); // warm up
    let mut times: Vec<f64> = (0..repeats)
        .map(|_| {
            let start = Instant::now();
            black_box(f());
            start.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (times[times.len() / 2], times[0], times[times.len() - 1])
}

fn report(group: &str, op: &str, layout: &str, n: usize, per: usize, t: (f64, f64, f64), extra: serde_json::Value) {
    let mut obj = serde_json::json!({
        "group": group, "op": op, "layout": layout, "n": n,
        "median_s": t.0, "min_s": t.1, "max_s": t.2,
        "ns_per_item": t.0 * 1e9 / per.max(1) as f64,
    });
    if let serde_json::Value::Object(map) = extra {
        obj.as_object_mut().unwrap().extend(map);
    }
    println!("{obj}");
}

fn iedges(n: usize, repeats: usize) {
    let rows = make_rows(n);
    let mut source = SoA::with_capacity(n);
    for r in &rows {
        source.push(r);
    }
    let none = serde_json::json!({});

    // Adding rows one at a time, to storage that grows (by doubling) or is preallocated
    for prealloc in [false, true] {
        let cap = if prealloc { n } else { 0 };
        let suffix = if prealloc { "prealloc" } else { "grow" };
        let mut bytes = 0;
        let t = time(repeats, || {
            let mut v: Vec<IEdge> = Vec::with_capacity(cap);
            for r in &rows {
                v.push(*r);
            }
            bytes = v.capacity() * std::mem::size_of::<IEdge>();
            v.len()
        });
        report("iedges", &format!("add_row_{suffix}"), "aos", n, n, t, serde_json::json!({"bytes_per_row": bytes as f64 / n as f64}));
        let t = time(repeats, || {
            let mut s = SoA::with_capacity(cap);
            for r in &rows {
                s.push(r);
            }
            bytes = s.capacity_bytes();
            s.child.len()
        });
        report("iedges", &format!("add_row_{suffix}"), "soa", n, n, t, serde_json::json!({"bytes_per_row": bytes as f64 / n as f64}));
        let t = time(repeats, || {
            let mut b = Builders::with_capacity(cap);
            for r in &rows {
                b.push(r);
            }
            bytes = b.capacity_bytes();
            b.i64s[0].len()
        });
        report("iedges", &format!("add_row_{suffix}"), "arrow_builder", n, n, t, serde_json::json!({"bytes_per_row": bytes as f64 / n as f64}));
    }

    // Adding many rows at once (e.g. copying rows from another table), in 100 batches
    let batch = (n / 100).max(1);
    let rows_batch = &rows[..batch];
    let mut soa_batch = SoA::with_capacity(batch);
    for r in rows_batch {
        soa_batch.push(r);
    }
    let t = time(repeats, || {
        let mut v: Vec<IEdge> = Vec::new();
        for _ in 0..100 {
            v.extend_from_slice(rows_batch);
        }
        v.len()
    });
    report("iedges", "add_rows_bulk", "aos", n, 100 * batch, t, none.clone());
    let t = time(repeats, || {
        let mut s = SoA::default();
        for _ in 0..100 {
            s.extend(&soa_batch);
        }
        s.child.len()
    });
    report("iedges", "add_rows_bulk", "soa", n, 100 * batch, t, none.clone());
    let t = time(repeats, || {
        let mut b = Builders::with_capacity(0);
        for _ in 0..100 {
            b.extend(&soa_batch);
        }
        b.i64s[0].len()
    });
    report("iedges", "add_rows_bulk", "arrow_builder", n, 100 * batch, t, none.clone());

    // Turning builders into Arrow arrays: moves the buffers, so cheap; the builders are
    // then empty, so a table that keeps growing would need to keep a list of chunks
    let mut finish_times = Vec::new();
    for _ in 0..repeats {
        let mut b = Builders::with_capacity(0);
        b.extend(&source);
        let start = Instant::now();
        black_box(b.finish());
        finish_times.push(start.elapsed().as_secs_f64());
    }
    finish_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    report(
        "iedges",
        "builder_finish",
        "arrow_builder",
        n,
        n,
        (finish_times[repeats / 2], finish_times[0], finish_times[repeats - 1]),
        none.clone(),
    );

    // Reading: a scan of two columns, a filter, full rows at random, and sorting
    let aos: Vec<IEdge> = rows.clone();
    let mut b = Builders::with_capacity(n);
    b.extend(&source);
    let (a64, _a16) = b.finish();
    let t = time(repeats, || aos.iter().map(|e| e.child_right - e.child_left).sum::<i64>());
    report("iedges", "scan_span_sum", "aos", n, n, t, none.clone());
    let t = time(repeats, || source.child_right.iter().zip(&source.child_left).map(|(r, l)| r - l).sum::<i64>());
    report("iedges", "scan_span_sum", "soa", n, n, t, none.clone());
    let t = time(repeats, || a64[3].values().iter().zip(a64[2].values().iter()).map(|(r, l)| r - l).sum::<i64>());
    report("iedges", "scan_span_sum", "arrow_array", n, n, t, none.clone());

    let target = rows[n / 2].parent;
    let t = time(repeats, || aos.iter().enumerate().filter(|(_, e)| e.parent == target).map(|(i, _)| i).collect::<Vec<_>>());
    report("iedges", "filter_parent", "aos", n, n, t, none.clone());
    let t = time(repeats, || source.parent.iter().enumerate().filter(|(_, &p)| p == target).map(|(i, _)| i).collect::<Vec<_>>());
    report("iedges", "filter_parent", "soa", n, n, t, none.clone());

    let mut state = 12345u64;
    let random: Vec<usize> = (0..1_000_000)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) as usize) % n
        })
        .collect();
    let t = time(repeats, || random.iter().map(|&i| aos[i]).fold(0i64, |acc, e| acc ^ e.child ^ e.parent_left ^ e.child_chromosome as i64));
    report("iedges", "random_row_reads", "aos", n, random.len(), t, none.clone());
    let t = time(repeats, || random.iter().map(|&i| source.row(i)).fold(0i64, |acc, e| acc ^ e.child ^ e.parent_left ^ e.child_chromosome as i64));
    report("iedges", "random_row_reads", "soa", n, random.len(), t, none.clone());

    // Sort by (child_chromosome, child, child_left), as Tables.sort() does for iedges
    let mut shuffled: Vec<u32> = (0..n as u32).collect();
    let mut s2 = 99u64;
    for i in (1..n).rev() {
        s2 = s2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        shuffled.swap(i, ((s2 >> 33) as usize) % (i + 1));
    }
    let aos_shuffled: Vec<IEdge> = shuffled.iter().map(|&i| aos[i as usize]).collect();
    let soa_shuffled = source.take(&shuffled);
    let t = time(repeats, || {
        let mut v = aos_shuffled.clone();
        v.sort_unstable_by_key(|e| (e.child_chromosome, e.child, e.child_left));
        v.len()
    });
    report("iedges", "sort", "aos", n, n, t, none.clone());
    let t = time(repeats, || {
        let s = &soa_shuffled;
        let mut perm: Vec<u32> = (0..n as u32).collect();
        perm.sort_unstable_by_key(|&i| {
            let i = i as usize;
            (s.child_chromosome[i], s.child[i], s.child_left[i])
        });
        s.take(&perm).child.len()
    });
    report("iedges", "sort", "soa", n, n, t, none.clone());
}

fn metadata(n: usize, repeats: usize) {
    // Values that are already encoded (as JSON), so storage costs are separate from
    // encoding costs
    for (size_name, value) in [
        ("empty", serde_json::Value::Null),
        ("small", serde_json::json!({"events": {"crossover": [123456, 123459]}})),
        ("large", serde_json::json!({"origin": "x".repeat(1000), "id": 1})),
    ] {
        let encoded: Vec<Vec<u8>> = (0..n)
            .map(|_| if value.is_null() { Vec::new() } else { serde_json::to_vec(&value).unwrap() })
            .collect();
        let t = time(repeats, || {
            (0..n).map(|_| if value.is_null() { 0 } else { serde_json::to_vec(&value).unwrap().len() }).sum::<usize>()
        });
        report("metadata", "encode_json", size_name, n, n, t, serde_json::json!({}));

        let mut bytes = 0;
        let t = time(repeats, || {
            let mut data: Vec<u8> = Vec::new();
            let mut offsets: Vec<u64> = Vec::with_capacity(1);
            offsets.push(0);
            for e in &encoded {
                data.extend_from_slice(e);
                offsets.push(data.len() as u64);
            }
            bytes = data.capacity() + 8 * offsets.capacity();
            offsets.len()
        });
        report("metadata", "add_row", &format!("packed_{size_name}"), n, n, t, serde_json::json!({"bytes_per_row": bytes as f64 / n as f64}));
        let t = time(repeats, || {
            let mut rows: Vec<Vec<u8>> = Vec::new();
            for e in &encoded {
                rows.push(e.clone());
            }
            bytes = 24 * rows.capacity() + rows.iter().map(|r| r.capacity()).sum::<usize>();
            rows.len()
        });
        report("metadata", "add_row", &format!("vec_per_row_{size_name}"), n, n, t, serde_json::json!({"bytes_per_row": bytes as f64 / n as f64}));
        let t = time(repeats, || {
            let mut b = LargeBinaryBuilder::new();
            for e in &encoded {
                b.append_value(e);
            }
            let a = b.finish();
            bytes = a.get_buffer_memory_size();
            a.len()
        });
        report("metadata", "add_row", &format!("arrow_large_binary_{size_name}"), n, n, t, serde_json::json!({"bytes_per_row": bytes as f64 / n as f64}));
    }
}

fn main() {
    let quick = std::env::args().any(|a| a == "--quick");
    let sizes: &[usize] = if quick { &SIZES[..2] } else { &SIZES };
    for &n in sizes {
        let repeats = if n >= 10_000_000 { 3 } else { 7 };
        iedges(n, repeats);
        if n <= 1_000_000 {
            metadata(n, repeats);
        }
    }
}
