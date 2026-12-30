//! Early allocation into an existing chunk index inserts the new chunks
//! through the index in place, as libhdf5's `H5D__chunk_allocate` does,
//! instead of rewriting the index for every chunk. The files stay about as
//! large as libhdf5's, and v1 B-trees grow past two levels.

use std::path::{Path, PathBuf};
use std::process::Command;

use hdf5_pure_rust::{File, MutableFile};

fn h5py(script: &str, args: &[&str]) {
    let output = Command::new("python3")
        .args(["-c", script])
        .args(args)
        .output()
        .expect("run h5py");
    assert!(
        output.status.success(),
        "h5py failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Create `d`: an int32 dataset with fill value 7, unlimited in every
/// dimension, with libhdf5 (h5py).
fn create_dataset(
    path: &Path,
    libver: &str,
    shape: &[u64],
    chunks: &[u64],
    early: bool,
    gzip: bool,
) {
    let list = |values: &[u64]| {
        values
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",")
    };
    h5py(
        r#"
import sys, h5py, numpy as np
path, libver, shape, chunks, early, gzip = sys.argv[1:]
shape = tuple(int(n) for n in shape.split(","))
chunks = tuple(int(n) for n in chunks.split(","))
with h5py.File(path, "w", libver=libver) as f:
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_chunk(chunks)
    dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY if early == "true" else h5py.h5d.ALLOC_TIME_LATE)
    dcpl.set_fill_value(np.array(7, dtype="i4"))
    if gzip == "true":
        dcpl.set_deflate(4)
    space = h5py.h5s.create_simple(shape, (h5py.h5s.UNLIMITED,) * len(shape))
    h5py.h5d.create(f.id, b"d", h5py.h5t.NATIVE_INT32, space, dcpl=dcpl)
"#,
        &[
            path.to_str().unwrap(),
            libver,
            &list(shape),
            &list(chunks),
            &early.to_string(),
            &gzip.to_string(),
        ],
    );
}

/// Resize `d` to each shape in turn with libhdf5 (h5py), reopening the
/// file each time.
fn resize_with_libhdf5(path: &Path, shapes: &[Vec<u64>]) {
    let shapes = shapes
        .iter()
        .map(|shape| {
            shape
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect::<Vec<_>>()
        .join(";");
    h5py(
        r#"
import sys, h5py
for shape in sys.argv[2].split(";"):
    with h5py.File(sys.argv[1], "r+") as f:
        f["d"].resize(tuple(int(n) for n in shape.split(",")))
"#,
        &[path.to_str().unwrap(), &shapes],
    );
}

/// Check that `d` reads as all 7 with libhdf5, with every chunk allocated.
fn check_filled_with_libhdf5(path: &Path, chunks: usize) {
    h5py(
        r#"
import sys, h5py, numpy as np
with h5py.File(sys.argv[1], "r") as f:
    d = f["d"]
    assert d.id.get_num_chunks() == int(sys.argv[2]), d.id.get_num_chunks()
    data = d[:]
    assert (data == 7).all(), np.unique(data)
"#,
        &[path.to_str().unwrap(), &chunks.to_string()],
    );
}

/// The level of the v1 B-tree root of `d`.
fn v1_root_level(path: &Path) -> u8 {
    let file = File::open(path).unwrap();
    let root = file
        .dataset("d")
        .unwrap()
        .info()
        .unwrap()
        .layout
        .chunk_index_addr
        .unwrap();
    let bytes = std::fs::read(path).unwrap();
    let root = usize::try_from(root + file.userblock()).unwrap();
    assert_eq!(&bytes[root..root + 5], b"TREE\x01");
    bytes[root + 5]
}

struct Growth {
    name: &'static str,
    libver: &'static str,
    start: Vec<u64>,
    chunks: Vec<u64>,
    gzip: bool,
    shapes: Vec<Vec<u64>>,
}

/// Grow the same early-allocated dataset with this crate and with libhdf5;
/// the files must hold the same values and be about the same size.
fn check_growth_like_libhdf5(dir: &Path, growth: &Growth) {
    let path: PathBuf = dir.join(format!("{}.h5", growth.name));
    create_dataset(
        &path,
        growth.libver,
        &growth.start,
        &growth.chunks,
        true,
        growth.gzip,
    );
    let native = dir.join(format!("{}.native.h5", growth.name));
    std::fs::copy(&path, &native).unwrap();
    resize_with_libhdf5(&native, &growth.shapes);

    let mut file = MutableFile::open_rw(&path).unwrap();
    for shape in &growth.shapes {
        file.resize_dataset("d", shape).unwrap();
    }
    drop(file);

    let shape = growth.shapes.last().unwrap();
    let elements = shape.iter().product::<u64>() as usize;
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("d").unwrap();
    assert_eq!(dataset.shape().unwrap(), *shape);
    assert_eq!(
        dataset.read::<i32>().unwrap(),
        vec![7; elements],
        "{}",
        growth.name
    );
    let chunks = shape
        .iter()
        .zip(&growth.chunks)
        .map(|(&dim, &chunk)| dim.div_ceil(chunk) as usize)
        .product::<usize>();
    assert_eq!(dataset.num_chunks().unwrap(), chunks, "{}", growth.name);
    check_filled_with_libhdf5(&path, chunks);

    let size = std::fs::metadata(&path).unwrap().len();
    let native_size = std::fs::metadata(&native).unwrap().len();
    assert!(
        size * 100 <= native_size * 105,
        "{}: {size} bytes, libhdf5 {native_size}",
        growth.name
    );
}

#[test]
fn early_allocation_into_a_v1_btree_is_sized_like_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    for gzip in [false, true] {
        check_growth_like_libhdf5(
            dir.path(),
            &Growth {
                name: if gzip { "v1_gzip" } else { "v1" },
                libver: "earliest",
                start: vec![10],
                chunks: vec![10],
                gzip,
                shapes: (1..=20).map(|step| vec![10 + step * 1500]).collect(),
            },
        );
    }
}

#[test]
fn early_allocation_into_a_v2_btree_is_sized_like_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    check_growth_like_libhdf5(
        dir.path(),
        &Growth {
            name: "bt2",
            libver: "latest",
            start: vec![10, 10],
            chunks: vec![10, 10],
            gzip: false,
            shapes: (1..=20)
                .map(|step| vec![10 + step * 50, 10 + step * 50])
                .collect(),
        },
    );
}

#[test]
fn early_allocation_into_a_filtered_v2_btree_is_sized_like_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    check_growth_like_libhdf5(
        dir.path(),
        &Growth {
            name: "bt2_gzip",
            libver: "latest",
            start: vec![4, 4],
            chunks: vec![4, 4],
            gzip: true,
            shapes: (1..=10)
                .map(|step| vec![4 + step * 30, 4 + step * 7])
                .collect(),
        },
    );
}

#[test]
fn early_allocation_grows_a_v1_btree_past_two_levels() {
    // 4600 chunks of one element: more than the 64 * 64 a two-level tree
    // with the default K of 32 holds.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("deep_early.h5");
    create_dataset(&path, "earliest", &[1], &[1], true, false);
    let mut file = MutableFile::open_rw(&path).unwrap();
    file.resize_dataset("d", &[3000]).unwrap();
    file.resize_dataset("d", &[4600]).unwrap();
    drop(file);
    assert!(v1_root_level(&path) >= 2);

    {
        let file = File::open(&path).unwrap();
        let dataset = file.dataset("d").unwrap();
        assert_eq!(dataset.num_chunks().unwrap(), 4600);
        assert_eq!(dataset.read::<i32>().unwrap(), vec![7; 4600]);
    }
    check_filled_with_libhdf5(&path, 4600);

    // libhdf5 can keep inserting into the tree.
    h5py(
        r#"
import sys, h5py, numpy as np
with h5py.File(sys.argv[1], "r+") as f:
    d = f["d"]
    d.resize((5000,))
    d[4590:4610] = 3
with h5py.File(sys.argv[1], "r") as f:
    expected = np.full(5000, 7, dtype="i4")
    expected[4590:4610] = 3
    np.testing.assert_array_equal(f["d"][:], expected)
    assert f["d"].id.get_num_chunks() == 5000
"#,
        &[path.to_str().unwrap()],
    );
}

#[test]
fn write_chunk_grows_a_v1_btree_past_two_levels() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("deep_write.h5");
    let count = 4500_u64;
    create_dataset(&path, "earliest", &[count], &[1], false, false);
    let mut file = MutableFile::open_rw(&path).unwrap();
    for i in 0..count {
        file.write_chunk("d", &[i], &(i as i32).to_le_bytes())
            .unwrap();
    }
    // Replace a chunk in the middle of the tree.
    file.write_chunk("d", &[2000], &(-1_i32).to_le_bytes())
        .unwrap();
    drop(file);
    assert!(v1_root_level(&path) >= 2);

    let mut expected = (0..count as i32).collect::<Vec<_>>();
    expected[2000] = -1;
    {
        let file = File::open(&path).unwrap();
        let dataset = file.dataset("d").unwrap();
        assert_eq!(dataset.num_chunks().unwrap(), count as usize);
        assert_eq!(dataset.read::<i32>().unwrap(), expected);
    }

    // The nodes are updated in place: the file is about as large as the
    // chunks, the replaced chunk and one tree's worth of nodes.
    let native = dir.path().join("deep_write.native.h5");
    create_dataset(&native, "earliest", &[count], &[1], false, false);
    h5py(
        r#"
import sys, h5py, numpy as np
count = int(sys.argv[3])
with h5py.File(sys.argv[2], "r+") as f:
    f["d"][:] = np.arange(count, dtype="i4")
    f["d"][2000] = -1
with h5py.File(sys.argv[1], "r") as f, h5py.File(sys.argv[2], "r") as g:
    np.testing.assert_array_equal(f["d"][:], g["d"][:])
    assert f["d"].id.get_num_chunks() == count
"#,
        &[
            path.to_str().unwrap(),
            native.to_str().unwrap(),
            &count.to_string(),
        ],
    );
    let size = std::fs::metadata(&path).unwrap().len();
    let native_size = std::fs::metadata(&native).unwrap().len();
    assert!(
        size * 100 <= native_size * 110,
        "{size} bytes, libhdf5 {native_size}"
    );
}
