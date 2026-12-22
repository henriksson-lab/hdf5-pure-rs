use std::io::Cursor;
use std::process::Command;

use hdf5_pure_rust::format::global_heap::{
    read_global_heap_object, read_global_heap_objects_batched, visit_global_heap_object,
    GlobalHeapCollection, GlobalHeapObjectCache, GlobalHeapRef,
};
use hdf5_pure_rust::format::superblock::Superblock;
use hdf5_pure_rust::hl::plist::file_create::FileSpaceStrategy;
use hdf5_pure_rust::io::reader::HdfReader;
use hdf5_pure_rust::{File, WritableFile};

fn verify_heap(
    reader: &mut HdfReader<Cursor<&[u8]>>,
    addr: u64,
    header_len: u64,
    expected: &[&[u8]],
) {
    let header = GlobalHeapCollection::decode_header(reader, addr).unwrap();
    assert_eq!(reader.position().unwrap(), addr + header_len);
    let collection = GlobalHeapCollection::walk_objects(reader, &header).unwrap();
    let mut refs = Vec::new();
    let mut cache = GlobalHeapObjectCache::new();
    for &value in expected {
        let index = collection
            .iter_objects()
            .find_map(|(index, bytes)| (bytes == value).then_some(index))
            .expect("expected object in decoded collection");
        let object_ref = GlobalHeapRef {
            collection_addr: addr,
            object_index: index,
        };
        assert_eq!(read_global_heap_object(reader, &object_ref).unwrap(), value);
        visit_global_heap_object(reader, &object_ref, |bytes| {
            assert_eq!(bytes, value);
            Ok(())
        })
        .unwrap();
        cache
            .visit_object(reader, &object_ref, |bytes| {
                assert_eq!(bytes, value);
                Ok(())
            })
            .unwrap();
        refs.push(object_ref);
    }

    refs.extend([refs[0].clone()]);
    let mut expected = expected.to_vec();
    expected.push(expected[0]);
    assert_eq!(
        read_global_heap_objects_batched(reader, &refs).unwrap(),
        expected
    );
}

#[test]
fn native_heap_aligns_collection_and_object_headers_for_narrow_sizes() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Command::new("python3")
        .args([
            "-c",
            r#"
import sys, h5py, numpy as np
from pathlib import Path
from h5py import h5f, h5p
root = Path(sys.argv[1])
strings = ["gamma", "", "猫"]
dtype = h5py.string_dtype("utf-8")
for address, width in [(2, 2), (4, 4), (8, 4), (4, 8), (8, 8)]:
    path = root / f"a{address}-s{width}.h5"
    fcpl = h5p.create(h5p.FILE_CREATE)
    fcpl.set_sizes(address, width)
    with h5py.File(h5f.create(bytes(path), fcpl=fcpl)) as f:
        f.create_dataset("strings", data=np.array(strings, dtype=dtype))
        f.attrs.create("labels", np.array(["β", "table"], dtype=dtype))
    with h5py.File(path, "r") as f:
        assert f["strings"].asstr()[:].tolist() == strings
        assert f.attrs["labels"].tolist() == ["β", "table"]
"#,
        ])
        .arg(dir.path())
        .output()
        .expect("run h5py narrow global heap fixture generator");
    assert!(
        fixture.status.success(),
        "{}",
        String::from_utf8_lossy(&fixture.stderr)
    );

    for (address, width) in [(2, 2), (4, 4), (8, 4), (4, 8), (8, 8)] {
        let path = dir.path().join(format!("a{address}-s{width}.h5"));
        let image = std::fs::read(&path).unwrap();
        let mut reader = HdfReader::new(Cursor::new(image.as_slice()));
        Superblock::read(&mut reader).unwrap();
        assert_eq!(
            (reader.sizeof_addr(), reader.sizeof_size()),
            (address, width)
        );
        let addr = image.windows(4).position(|bytes| bytes == b"GCOL").unwrap() as u64;
        verify_heap(
            &mut reader,
            addr,
            16,
            &[b"gamma", b"", "猫".as_bytes(), "β".as_bytes(), b"table"],
        );

        let file = File::open(path).unwrap();
        assert_eq!(
            file.dataset("strings").unwrap().read_strings().unwrap(),
            ["gamma", "", "猫"]
        );
        let attr = file.attr("labels").unwrap();
        if address == 2 {
            assert_eq!(attr.msg.data.len(), attr.msg.data_size().unwrap());
        }
        assert_eq!(attr.read_strings().unwrap(), ["β", "table"]);
    }
}

#[test]
fn narrow_heaps_written_by_rust_reopen_in_hdf5() {
    let dir = tempfile::tempdir().unwrap();
    for (address, width) in [(8, 2), (8, 4)] {
        let path = dir.path().join(format!("written-a{address}-s{width}.h5"));
        let mut file = WritableFile::create_with_options(
            &path,
            0,
            2,
            address,
            width,
            FileSpaceStrategy::Aggregate,
            false,
            1,
            4096,
        )
        .unwrap();
        file.new_dataset_builder("strings")
            .write_vlen_utf8_strings(&["gamma", "", "猫"])
            .unwrap();
        file.close().unwrap();

        let output = Command::new("python3")
            .args([
                "-c",
                r#"
import sys, h5py
with h5py.File(sys.argv[1]) as f:
    assert f["strings"].asstr()[:].tolist() == ["gamma", "", "猫"]
"#,
            ])
            .arg(&path)
            .output()
            .expect("run h5py on Rust-written file");
        assert!(
            output.status.success(),
            "a{address}/s{width}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn old_packed_heap_images_are_read_when_native_alignment_does_not_fit() {
    let values = [b"alpha".as_slice(), b"", b"omega"];
    for width in [2, 4] {
        for with_free_object in [false, true] {
            // Narrow headers emitted by the earlier Rust cache and engine
            // serializers, including the optional collection free space.
            let mut image = b"GCOL\x01\0\0\0".to_vec();
            image.resize(8 + width, 0);
            for (index, value) in values.iter().enumerate() {
                image.extend_from_slice(&((index + 1) as u16).to_le_bytes());
                image.extend_from_slice(&[0; 6]);
                image.extend_from_slice(&(value.len() as u64).to_le_bytes()[..width]);
                image.extend_from_slice(value);
                image.resize(
                    image.len() + (value.len().next_multiple_of(8) - value.len()),
                    0,
                );
            }
            if with_free_object {
                let free_len = 4096 - image.len() as u64;
                image.extend_from_slice(&[0; 8]);
                image.extend_from_slice(&free_len.to_le_bytes()[..width]);
                image.resize(4096, 0);
            } else {
                image.resize(image.len().next_multiple_of(8), 0);
            }
            let collection_size = image.len() as u64;
            image[8..8 + width].copy_from_slice(&collection_size.to_le_bytes()[..width]);

            let mut reader = HdfReader::new(Cursor::new(image.as_slice()));
            reader.set_sizeof_size(width as u8);
            verify_heap(&mut reader, 0, (8 + width) as u64, &values);
        }
    }
}
