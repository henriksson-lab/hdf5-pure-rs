use std::io::Cursor;
use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::btree_v2::BTreeV2Header;
use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::format::superblock::Superblock;
use hdf5_pure_rust::io::reader::HdfReader;
use hdf5_pure_rust::{File, MutableFile};

const USERBLOCK_SIZE: usize = 512;
const SIDE: usize = 20;

fn h5py(path: &Path, script: &str, args: &[&str]) {
    let result = Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .args(args)
        .output()
        .expect("run h5py reference");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

fn read_tree(bytes: &[u8], index_addr: u64) -> BTreeV2Header {
    let mut reader = HdfReader::new(Cursor::new(bytes));
    let superblock = Superblock::read(&mut reader).unwrap();
    assert_eq!(superblock.base_addr, USERBLOCK_SIZE as u64);
    BTreeV2Header::read_at(&mut reader, index_addr).unwrap()
}

#[test]
fn v2_btree_mutations_preserve_the_index_header_and_relative_node_addresses() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v2_btree_userblock.h5");
    h5py(
        &path,
        r#"
import sys, h5py, numpy as np

with h5py.File(sys.argv[1], "w", libver=("v110", "v110"), userblock_size=512) as f:
    data = f.create_dataset("data", data=np.arange(20 * 20, dtype="<i4").reshape((20, 20)),
                            chunks=(1, 1), maxshape=(None, None), fillvalue=-7,
                            compression="gzip")
    f["alias"] = data
with open(sys.argv[1], "rb+") as f:
    f.write(b"v2 B-tree userblock")
"#,
        &[],
    );
    let file = File::open(&path).unwrap();
    let layout = file.dataset("data").unwrap().info().unwrap().layout;
    assert_eq!(layout.chunk_index_type, Some(ChunkIndexType::BTreeV2));
    let index_addr = layout.chunk_index_addr.unwrap();
    drop(file);
    let original = std::fs::read(&path).unwrap();
    let mut previous_root = read_tree(&original, index_addr).root_addr;

    for (columns, root_magic) in [(12, b"BTIN"), (1, b"BTLF")] {
        let mut file = MutableFile::open_rw(&path).unwrap();
        file.resize_dataset("data", &[SIDE as u64, columns as u64])
            .unwrap();
        file.resize_dataset("data", &[SIDE as u64, SIDE as u64])
            .unwrap();
        drop(file);

        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..USERBLOCK_SIZE], &original[..USERBLOCK_SIZE]);
        let tree = read_tree(&bytes, index_addr);
        assert_eq!(tree.total_records, (SIDE * columns) as u64);
        assert_ne!(tree.root_addr, previous_root);
        previous_root = tree.root_addr;
        let root_pos = USERBLOCK_SIZE + usize::try_from(tree.root_addr).unwrap();
        assert_eq!(&bytes[root_pos..root_pos + 4], root_magic);

        let file = File::open(&path).unwrap();
        assert_eq!(file.eoa(), bytes.len() as u64);
        let data = file.dataset("alias").unwrap();
        assert_eq!(
            data.info().unwrap().layout.chunk_index_addr,
            Some(index_addr)
        );
        assert_eq!(data.num_chunks().unwrap(), SIDE * columns);
        let expected = (0..SIDE * SIDE)
            .map(|index| {
                if index % SIDE < columns {
                    index as i32
                } else {
                    -7
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(data.read::<i32>().unwrap(), expected);
        h5py(
            &path,
            r#"
import sys, h5py, numpy as np

columns = int(sys.argv[2])
expected = np.arange(20 * 20, dtype="<i4").reshape((20, 20))
expected[:, columns:] = -7
with h5py.File(sys.argv[1], "r") as f:
    data = f["data"]
    assert data.id == f["alias"].id
    assert data.id.get_num_chunks() == 20 * columns
    np.testing.assert_array_equal(data[:], expected)
"#,
            &[&columns.to_string()],
        );
    }

    let mut file = MutableFile::open_rw(&path).unwrap();
    file.write_chunk("data", &[0, 0], &901_i32.to_le_bytes())
        .unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(read_tree(&bytes, index_addr).root_addr, previous_root);
    file.write_chunk("data", &[0, 1], &902_i32.to_le_bytes())
        .unwrap();
    drop(file);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[..USERBLOCK_SIZE], &original[..USERBLOCK_SIZE]);
    let tree = read_tree(&bytes, index_addr);
    // The new record goes into the root leaf in place.
    assert_eq!(tree.root_addr, previous_root);
    assert_eq!(tree.total_records, SIDE as u64 + 1);
    let file = File::open(&path).unwrap();
    assert_eq!(file.eoa(), bytes.len() as u64);
    let data = file.dataset("alias").unwrap();
    assert_eq!(
        data.info().unwrap().layout.chunk_index_addr,
        Some(index_addr)
    );
    let mut expected = vec![-7; SIDE * SIDE];
    for row in 0..SIDE {
        expected[row * SIDE] = (row * SIDE) as i32;
    }
    expected[..2].copy_from_slice(&[901, 902]);
    assert_eq!(data.read::<i32>().unwrap(), expected);
    h5py(
        &path,
        r#"
import sys, h5py, numpy as np

expected = np.full((20, 20), -7, dtype="<i4")
expected[:, 0] = np.arange(20) * 20
expected[0, :2] = [901, 902]
with h5py.File(sys.argv[1], "r") as f:
    data = f["data"]
    assert data.id == f["alias"].id
    assert data.id.get_num_chunks() == 21
    np.testing.assert_array_equal(data[:], expected)
"#,
        &[],
    );
}
