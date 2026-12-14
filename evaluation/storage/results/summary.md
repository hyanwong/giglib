### In memory: iedge table, 1M rows (ns per row; median)

| Operation | Rust AoS | Rust SoA | Rust Arrow | numpy AoS | numpy SoA | giglib now |
|---|---|---|---|---|---|---|
| Add a row (storage grows) | 12.7 | 18.4 | 27.6 | 736 | 912 | 2.67e+03 |
| Add a row (preallocated) | 4.66 | 10.2 | 13.8 | 450 | 839 | 2.58e+03 |
| Add rows in bulk (100 batches, from empty) | 18.3 | 18.4 | 19 | 32.3 | 428 | 246 |
| Scan two columns (sum of spans) | 1.53 | 0.305 | 0.293 | 3.4 | 1.52 |  |
| Filter one column (parent == x) | 1.44 | 0.462 |  | 1.3 | 0.263 |  |
| Read a whole row, at random | 9.34 | 8.51 |  | 736 | 1.86e+03 | 1.12e+03 |
| Sort (chromosome, child, left) | 77.5 | 125 |  | 467 | 333 |  |
| Bytes per row (preallocated / grown) | 64 / 67.1 | 60 / 62.9 | 60 / 62.9 | 60 / 63.9 | 60 / 63.9 | 60 / 63.2 |

giglib add_row + validate(): 3.77e+03 ns/row, of which validate() 224 ns/row
Stale view check: {'view_shares_memory_before': True, 'view_sees_edit_after_growth': False}

### In memory: row metadata, 1M rows (ns per row, and bytes per row)

| Metadata | Rust: encode JSON | Rust: packed + offsets | Rust: Vec per row | Rust: Arrow builder | Python: encode JSON | Python: objects (now) | Python: packed + offsets |
|---|---|---|---|---|---|---|---|
| empty | 4.1e-05 | 2.06 (8.39 B) | 11.4 (25.2 B) | 4.77 (8.4 B) | 10.5 | 391 (72.4 B) | 62.8 (8 B) |
| small | 98.4 | 20.3 (50.3 B) | 50.5 (65.2 B) | 19.3 (75.5 B) | 2.46e+03 | 392 (576 B) | 101 (52.5 B) |
| large | 818 | 1.03e+03 (1.08e+03 B) | 267 (1.05e+03 B) | 606 (1.08e+03 B) | 5.88e+03 | 557 (1.34e+03 B) | 249 (1.12e+03 B) |

### Datasets, and costs independent of the format

| Dataset | Nodes | Iedges | Individuals | Mutations | Raw MB | To columns s | Build Tables s | Validate s |
|---|---|---|---|---|---|---|---|---|
| single_origin | 989 | 1,153 | 0 | 0 | 0.0996 | 0.00209 | 0.00221 | 0.000434 |
| rearrangements | 3,001 | 5,816 | 0 | 3,020 | 0.563 | 0.0006 | 0.00674 | 0.000842 |
| two_chromosomes | 1,241 | 4,880 | 620 | 0 | 0.355 | 0.000288 | 0.00226 | 0.000525 |
| indels | 12,654 | 33,814 | 2,000 | 16,051 | 3.15 | 0.00573 | 0.095 | 0.0447 |
| synthetic_10000 | 5,000 | 10,000 | 0 | 1,000 | 0.982 | 0.0187 | 0.0184 |  |
| synthetic_100000 | 50,000 | 100,000 | 0 | 10,000 | 9.82 | 0.195 | 0.311 |  |
| synthetic_1000000 | 500,000 | 1,000,000 | 0 | 100,000 | 98.2 | 1.78 | 2.64 |  |
| synthetic_10000000 | 5,000,000 | 10,000,000 | 0 | 1,000,000 | 982 | 27.2 |  |  |
| synthetic_1000000_none_metadata | 500,000 | 1,000,000 | 0 | 100,000 | 78.3 | 0.0642 | 1.08 |  |
| synthetic_1000000_large_metadata | 500,000 | 1,000,000 | 0 | 100,000 | 591 | 3.28 | 3.07 |  |

### Files: `indels` (12,654 nodes, 33,814 iedges, 2,000 individuals, 16,051 mutations; 3.15 MB of columns)

| Format | MB | Ratio | Files | Write s (MB/s) | Read all s (MB/s) | Read 1 column s | Read 1000 rows s | Read node metadata s | Write peak MB (above the input) | Read peak MB (with the data) | Lossless |
|---|---|---|---|---|---|---|---|---|---|---|---|
| zarr dir-none-chunk65536 | 2.71 | 1.2 | 51 | 0.0819 (38.4) | 0.0303 (104) | 0.00123 | 0.00678 | 0.00138 |  |  | yes |
| zarr dir-lz4-chunk65536 | 0.665 | 4.7 | 51 | 0.1 (31.5) | 0.0415 (75.8) | 0.00143 | 0.011 | 0.00171 |  |  | yes |
| zarr dir-zstd-chunk65536 | 0.679 | 4.6 | 51 | 0.0983 (32) | 0.0372 (84.5) | 0.00142 | 0.0109 | 0.00149 |  |  | yes |
| zarr dir-zstd-shuffle-chunk65536 | 0.572 | 5.5 | 51 | 0.134 (23.4) | 0.0481 (65.4) | 0.00155 | 0.0125 | 0.00186 |  |  | yes |
| zarr dir-zstd-chunk1048576 | 0.679 | 4.6 | 51 | 0.213 (14.8) | 0.053 (59.4) | 0.00177 | 0.0135 | 0.00216 |  |  | yes |
| zarr dir-zstd-chunk65536-sharded | 0.694 | 4.5 | 51 | 0.118 (26.6) | 0.0524 (60) | 0.00183 | 0.014 | 0.00198 |  |  | yes |
| zarr zip-zstd-chunk65536 | 0.686 | 4.6 | 1 | 0.0593 (53) | 0.0316 (99.6) | 0.00125 | 0.0092 | 0.00136 |  |  | yes |
| zarr zip-zstd-chunk65536-sharded | 0.701 | 4.5 | 1 | 0.0658 (47.8) | 0.0404 (77.9) | 0.0017 | 0.0117 | 0.00139 |  |  | yes |
| kastore file-none | 3.15 | 1 | 1 | 0.00315 (997) | 0.0016 (1.97e+03) | 0.000186 | 0.000455 | 0.000134 |  |  | yes |
| arrow-ipc dir-none-mmap | 3.15 | 1 | 4 | 0.00233 (1.35e+03) | 0.000604 (5.21e+03) | 0.000167 | 0.000236 | 8.46e-05 |  |  | yes |
| arrow-ipc dir-none | 3.15 | 1 | 4 | 0.00263 (1.19e+03) | 0.000942 (3.34e+03) | 0.000345 | 0.000417 | 0.000127 |  |  | yes |
| arrow-ipc dir-lz4-mmap | 1.03 | 3 | 4 | 0.00281 (1.12e+03) | 0.00149 (2.11e+03) | 0.000417 | 0.000469 | 0.000205 |  |  | yes |
| arrow-ipc dir-zstd-mmap | 0.655 | 4.8 | 4 | 0.00331 (949) | 0.00156 (2.01e+03) | 0.000682 | 0.000818 | 0.000245 |  |  | yes |
| parquet dir-none-rg1048576 | 1.52 | 2.1 | 4 | 0.0125 (252) | 0.00186 (1.69e+03) | 0.000382 | 0.000771 | 0.000323 |  |  | yes |
| parquet dir-snappy-rg1048576 | 1.13 | 2.8 | 4 | 0.0145 (217) | 0.00199 (1.58e+03) | 0.000413 | 0.000651 | 0.00026 |  |  | yes |
| parquet dir-zstd-rg1048576 | 0.895 | 3.5 | 4 | 0.019 (165) | 0.00225 (1.4e+03) | 0.000474 | 0.00129 | 0.000378 |  |  | yes |
| parquet dir-zstd-rg65536 | 0.895 | 3.5 | 4 | 0.0178 (177) | 0.00273 (1.15e+03) | 0.000589 | 0.0013 | 0.000636 |  |  | yes |

Independent of the format: to columns 0.00573 s, decode node metadata 0.000758 s, build Tables 0.095 s, validate 0.0447 s

### Files: `synthetic_10000000` (5,000,000 nodes, 10,000,000 iedges, 0 individuals, 1,000,000 mutations; 982 MB of columns)

| Format | MB | Ratio | Files | Write s (MB/s) | Read all s (MB/s) | Read 1 column s | Read 1000 rows s | Read node metadata s | Write peak MB (above the input) | Read peak MB (with the data) | Lossless |
|---|---|---|---|---|---|---|---|---|---|---|---|
| zarr dir-none-chunk65536 | 960 | 1 | 4781 | 2.06 (477) | 0.849 (1.16e+03) | 0.031 | 0.0085 | 0.511 | 353 | 963 | yes |
| zarr dir-lz4-chunk65536 | 273 | 3.6 | 4781 | 2.95 (333) | 1.7 (578) | 0.0704 | 0.0174 | 0.939 | 82.4 | 982 | yes |
| zarr dir-zstd-chunk65536 | 265 | 3.7 | 4781 | 4.13 (238) | 1.95 (504) | 0.0671 | 0.0183 | 1.21 | 101 | 950 | yes |
| zarr dir-zstd-shuffle-chunk65536 | 226 | 4.4 | 4781 | 3.94 (249) | 1.71 (575) | 0.0714 | 0.0179 | 0.813 | 505 | 968 | yes |
| zarr dir-zstd-chunk1048576 | 270 | 3.6 | 336 | 1.62 (607) | 0.589 (1.67e+03) | 0.0261 | 0.118 | 0.132 | 21.1 | 844 | yes |
| zarr dir-zstd-chunk65536-sharded | 265 | 3.7 | 54 | 3.33 (294) | 1.51 (652) | 0.0601 | 0.0256 | 0.703 | 297 | 1.01e+03 | yes |
| zarr zip-zstd-chunk65536 | 266 | 3.7 | 1 | 3.72 (264) | 1.49 (660) | 0.0659 | 0.0333 | 0.775 | 103 | 976 | yes |
| zarr zip-zstd-chunk65536-sharded | 265 | 3.7 | 1 | 3.47 (283) | 1.67 (588) | 0.0556 | 0.0218 | 0.644 | 0 | 1.15e+03 | yes |
| kastore file-none | 982 | 1 | 1 | 0.838 (1.17e+03) | 0.351 (2.79e+03) | 0.0212 | 0.0998 | 0.0716 | 1.18e+03 | 1.87e+03 | yes |
| arrow-ipc dir-none-mmap | 982 | 1 | 4 | 0.432 (2.27e+03) | 0.24 (4.09e+03) | 0.0503 | 0.0334 | 0.0868 | 274 | 1.55e+03 | yes |
| arrow-ipc dir-none | 982 | 1 | 4 | 0.443 (2.21e+03) | 0.337 (2.91e+03) | 0.119 | 0.112 | 0.102 | 0 | 1.55e+03 | yes |
| arrow-ipc dir-lz4-mmap | 430 | 2.3 | 4 | 0.675 (1.45e+03) | 0.303 (3.24e+03) | 0.0777 | 0.0735 | 0.131 | 379 | 1.98e+03 | yes |
| arrow-ipc dir-zstd-mmap | 258 | 3.8 | 4 | 0.966 (1.02e+03) | 0.54 (1.82e+03) | 0.227 | 0.227 | 0.187 | 0 | 1.49e+03 | yes |
| parquet dir-none-rg1048576 | 753 | 1.3 | 4 | 1.83 (536) | 0.449 (2.19e+03) | 0.0409 | 0.0122 | 0.213 | 0 | 1.36e+03 | yes |
| parquet dir-snappy-rg1048576 | 418 | 2.3 | 4 | 3.06 (321) | 0.708 (1.39e+03) | 0.0617 | 0.0184 | 0.308 | 415 | 1.75e+03 | yes |
| parquet dir-zstd-rg1048576 | 276 | 3.6 | 4 | 3.77 (260) | 0.726 (1.35e+03) | 0.0804 | 0.0229 | 0.286 | 0 | 1.28e+03 | yes |
| parquet dir-zstd-rg65536 | 379 | 2.6 | 4 | 6.33 (155) | 0.935 (1.05e+03) | 0.0865 | 0.00487 | 0.531 | 220 | 1.22e+03 | yes |

Independent of the format: to columns 27.2 s, decode node metadata 27.2 s

### Saving a growing iedge table in 100 batches (1,000,000 rows in all)

| Method | Total s | Last batch s |
|---|---|---|
| zarr-dir-zstd | 4.4 | 0.0298 |
| zarr-dir-zstd-sharded-1M | 5.84 | 0.2 |
| arrow-ipc-stream-zstd | 0.209 | 0.000717 |
| parquet-zstd (unreadable until closed) | 0.693 | 0.00678 |
| kastore (rewrite) | 2.43 | 0.0303 |

### Zarr v3 interoperability: zarr-python and zarrs (Rust)

| Dataset | Written by Python as | Raw MB | Python read s | Rust read s | Rust reads Python's | Python reads Rust's | ...sharded |
|---|---|---|---|---|---|---|---|
| rearrangements | python dir-zstd-chunk65536 | 0.563 | 0.0399 | 0.00244 | yes | yes | yes |
| rearrangements | python dir-zstd-chunk65536-sharded | 0.563 | 0.0447 | 0.00221 | yes | yes | yes |
| rearrangements | python dir-none-chunk65536 | 0.563 | 0.0331 | 0.00126 | yes | yes | yes |
| indels | python dir-zstd-chunk65536 | 3.15 | 0.0386 | 0.00447 | yes | yes | yes |
| indels | python dir-zstd-chunk65536-sharded | 3.15 | 0.046 | 0.00454 | yes | yes | yes |
| indels | python dir-none-chunk65536 | 3.15 | 0.0316 | 0.00172 | yes | yes | yes |
| synthetic_100000 | python dir-zstd-chunk65536 | 9.82 | 0.0581 | 0.0108 | yes | yes | yes |
| synthetic_100000 | python dir-zstd-chunk65536-sharded | 9.82 | 0.0612 | 0.0102 | yes | yes | yes |
| synthetic_100000 | python dir-none-chunk65536 | 9.82 | 0.0353 | 0.00345 | yes | yes | yes |
| synthetic_1000000 | python dir-zstd-chunk65536 | 98.2 | 0.159 | 0.0365 | yes | yes | yes |
| synthetic_1000000 | python dir-zstd-chunk65536-sharded | 98.2 | 0.14 | 0.0392 | yes | yes | yes |
| synthetic_1000000 | python dir-none-chunk65536 | 98.2 | 0.0989 | 0.0162 | yes | yes | yes |
| synthetic_10000000 | python dir-zstd-chunk65536 | 982 | 1.31 | 0.299 | yes | yes | yes |
| synthetic_10000000 | python dir-zstd-chunk65536-sharded | 982 | 1.27 | 0.332 | yes | yes | yes |
| synthetic_10000000 | python dir-none-chunk65536 | 982 | 0.879 | 0.159 | yes | yes | yes |

