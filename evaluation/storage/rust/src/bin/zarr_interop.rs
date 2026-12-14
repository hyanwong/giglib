//! Zarr v3 interoperability between Python (zarr-python) and Rust (zarrs).
//!
//!     zarr_interop read <store>                   # read every array, print checksums and the time
//!     zarr_interop copy <src> <dst> [--sharded]   # copy every array, with zstd, for Python to read
//!
//! Each array is read as raw bytes, so this works for any of the layout's types.

use std::sync::Arc;
use std::time::Instant;

use zarrs::array::codec::ZstdCodec;
use zarrs::array::{Array, ArrayBuilder, ArrayBytes};
use zarrs::filesystem::FilesystemStore;
use zarrs::group::{Group, GroupBuilder};
use zarrs::node::{Node, NodeMetadata};

fn arrays(node: &Node, out: &mut Vec<String>) {
    for child in node.children() {
        match child.metadata() {
            NodeMetadata::Array(_) => out.push(child.path().as_str().to_string()),
            NodeMetadata::Group(_) => arrays(child, out),
        }
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let src = Arc::new(FilesystemStore::new(&args[2])?);
    let root = Node::open(&src, "/")?;
    let mut names = Vec::new();
    arrays(&root, &mut names);
    names.sort();
    match args[1].as_str() {
        "read" => {
            let start = Instant::now();
            let mut total = 0usize;
            let mut sums = serde_json::Map::new();
            let mut blobs = Vec::new();
            for name in &names {
                let array = Array::open(src.clone(), name)?;
                let bytes: ArrayBytes = array.retrieve_array_subset(&array.subset_all())?;
                let bytes = bytes.into_fixed()?.into_owned();
                total += bytes.len();
                blobs.push((name.clone(), bytes));
            }
            let read_s = start.elapsed().as_secs_f64();
            for (name, bytes) in &blobs {
                sums.insert(name.clone(), serde_json::json!(format!("{:016x}", fnv1a(bytes))));
            }
            let attrs = Group::open(src.clone(), "/")?.attributes().clone();
            println!(
                "{}",
                serde_json::json!({"read_s": read_s, "bytes": total, "checksums": sums,
                                   "format_name": attrs.get("format_name")})
            );
        }
        "copy" => {
            let sharded = args.iter().any(|a| a == "--sharded");
            let dst = Arc::new(FilesystemStore::new(&args[3])?);
            let attrs = Group::open(src.clone(), "/")?.attributes().clone();
            let mut group = GroupBuilder::new().build(dst.clone(), "/")?;
            *group.attributes_mut() = attrs;
            group.store_metadata()?;
            let start = Instant::now();
            for name in &names {
                let parent = &name[..name.rfind('/').unwrap()];
                if Group::open(dst.clone(), parent).is_err() {
                    GroupBuilder::new().build(dst.clone(), parent)?.store_metadata()?;
                }
                let array = Array::open(src.clone(), name)?;
                let bytes: ArrayBytes = array.retrieve_array_subset(&array.subset_all())?;
                let n = array.shape()[0];
                let chunk = 65_536u64.min(n.max(1));
                let shard = if sharded { n.max(1).div_ceil(chunk) * chunk } else { chunk };
                let mut builder = ArrayBuilder::new(vec![n], vec![shard], array.data_type().clone(), array.fill_value().clone());
                builder.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(3, false))]);
                if sharded {
                    builder.subchunk_shape(vec![chunk]);
                }
                let out = builder.build(dst.clone(), name)?;
                out.store_metadata()?;
                if n > 0 {
                    out.store_array_subset(&out.subset_all(), bytes)?;
                }
            }
            println!("{}", serde_json::json!({"copy_s": start.elapsed().as_secs_f64(), "arrays": names.len()}));
        }
        other => return Err(format!("unknown command {other}").into()),
    }
    Ok(())
}
