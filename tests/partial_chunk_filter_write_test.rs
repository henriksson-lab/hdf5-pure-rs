use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{File, MutableFile};
use std::process::Command;

#[test]
fn direct_chunk_writes_keep_flagged_partial_chunks_raw_and_interiors_filtered() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("partial_filter_write.h5");
    let created = Command::new("python3")
        .args([
            "-c",
            r#"import ctypes
import sys
import h5py
import numpy as np

set_chunk_opts = ctypes.CDLL(h5py.h5p.__file__).H5Pset_chunk_opts
set_chunk_opts.argtypes = [ctypes.c_int64, ctypes.c_uint]
set_chunk_opts.restype = ctypes.c_int
dont_filter_partial_chunks = 0x0002
shape = (17, 67)
unlimited = h5py.h5s.UNLIMITED
with h5py.File(sys.argv[1], "w", libver=("v110", "v110")) as f:
    for name, maxshape in [("fixed", shape), ("ea", (17, unlimited)),
                           ("tree", (unlimited, unlimited))]:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((16, 64))
        dcpl.set_shuffle()
        dcpl.set_deflate(6)
        dcpl.set_fletcher32()
        assert set_chunk_opts(dcpl.id, dont_filter_partial_chunks) == 0
        space = h5py.h5s.create_simple(shape, maxshape)
        d = h5py.Dataset(h5py.h5d.create(f.id, name.encode(), h5py.h5t.STD_I32LE, space, dcpl=dcpl))
        d[:] = np.arange(17 * 67, dtype="<i4").reshape(shape)
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    if !created.status.success() {
        let stderr = String::from_utf8_lossy(&created.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py partial-chunk fixture creation failed: {stderr}");
    }

    let chunk_elements = 16 * 64;
    let encode =
        |values: Vec<i32>| -> Vec<u8> { values.into_iter().flat_map(i32::to_le_bytes).collect() };
    let interior = encode(vec![911; chunk_elements]);
    let right = encode((1000..1000 + chunk_elements as i32).collect());
    let bottom = encode((2000..2000 + chunk_elements as i32).collect());
    let corner = encode((3000..3000 + chunk_elements as i32).collect());
    {
        let mut file = MutableFile::open_rw(&path).unwrap();
        for (name, kind) in [
            ("fixed", ChunkIndexType::FixedArray),
            ("ea", ChunkIndexType::ExtensibleArray),
            ("tree", ChunkIndexType::BTreeV2),
        ] {
            let layout = file.dataset(name).unwrap().info().unwrap().layout;
            assert_eq!(layout.chunk_index_type, Some(kind));
            assert_eq!(layout.chunk_flags.unwrap() & 1, 1);
            for (coords, bytes) in [
                ([0, 0], &interior),
                ([0, 64], &right),
                ([16, 0], &bottom),
                ([16, 64], &corner),
            ] {
                file.write_chunk(name, &coords, bytes).unwrap();
            }
        }
    }

    let mut expected = Vec::new();
    for row in 0..17 {
        for col in 0..67 {
            let value = match (row == 16, col >= 64) {
                (false, false) => 911,
                (false, true) => 1000 + row * 64 + col - 64,
                (true, false) => 2000 + col,
                (true, true) => 3000 + col - 64,
            };
            expected.push(value);
        }
    }
    let file = File::open(&path).unwrap();
    for name in ["fixed", "ea", "tree"] {
        assert_eq!(file.dataset(name).unwrap().read::<i32>().unwrap(), expected);
    }

    let verified = Command::new("python3")
        .args([
            "-c",
            r#"import sys
import h5py
import numpy as np

right = np.arange(1000, 2024, dtype="<i4").reshape(16, 64)
bottom = np.arange(2000, 3024, dtype="<i4").reshape(16, 64)
corner = np.arange(3000, 4024, dtype="<i4").reshape(16, 64)
expected = np.full((17, 67), 911, dtype="<i4")
expected[:16, 64:] = right[:, :3]
expected[16, :64] = bottom[0]
expected[16, 64:] = corner[0, :3]
with h5py.File(sys.argv[1], "r") as f:
    for d in f.values():
        np.testing.assert_array_equal(d[:], expected)
        for coords, array in [((0, 64), right), ((16, 0), bottom), ((16, 64), corner)]:
            mask, data = d.id.read_direct_chunk(coords)
            assert mask == 0 and data == array.tobytes()
        mask, data = d.id.read_direct_chunk((0, 0))
        assert mask == 0 and len(data) < 16 * 64 * 4
"#,
        ])
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        verified.status.success(),
        "h5py partial-chunk verification failed: {}",
        String::from_utf8_lossy(&verified.stderr)
    );
}
