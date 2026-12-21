//! Internal multithreading for chunked reads (upstream B8: 1d946c7028 and
//! follow-ups). The thread pool setting is process-wide, so these checks
//! live in their own test binary and run as a single test.

use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::engine::threading::H5TSset_internal_threads;
use hdf5_pure_rust::{DatasetAccess, File};

fn h5py_write(path: &Path, script: &str) -> bool {
    let out = Command::new("python3")
        .arg("-c")
        .arg(format!(
            "import sys\ntry:\n    import h5py, numpy as np\nexcept ImportError:\n    sys.exit(77)\n\
             path = sys.argv[1]\n{script}\n"
        ))
        .arg(path)
        .output();
    match out {
        Ok(out) if out.status.success() => true,
        Ok(out) if out.status.code() == Some(77) => false,
        Ok(out) => panic!(
            "h5py fixture script failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(_) => false,
    }
}

#[test]
fn threaded_chunk_reads_match_serial_reads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("threads.h5");
    if !h5py_write(
        &path,
        "data = np.arange(101 * 37, dtype='<i4').reshape(101, 37)\n\
         with h5py.File(path, 'w') as f:\n\
         \x20   f.create_dataset('deflate', data=data, chunks=(16, 8), compression='gzip', shuffle=True)\n\
         \x20   f.create_dataset('plain', data=data, chunks=(16, 8))\n\
         \x20   f.create_dataset('fletcher', data=data, chunks=(16, 8), fletcher32=True)\n\
         \x20   f.create_dataset('sparse', shape=(101, 37), dtype='<i4', chunks=(16, 8), fillvalue=-5, compression='gzip')\n\
         \x20   f['sparse'][20:40, 9:30] = data[20:40, 9:30]\n\
         with h5py.File(path, 'a', libver='latest') as f:\n\
         \x20   f.create_dataset('btree2', data=data, chunks=(16, 8), maxshape=(None, None), compression='gzip')\n\
         \x20   f.create_dataset('farray', data=data, chunks=(16, 8), compression='gzip')",
    ) {
        return;
    }
    let names = ["deflate", "plain", "fletcher", "sparse", "btree2", "farray"];
    let file = File::open(&path).unwrap();
    let serial = names
        .iter()
        .map(|name| {
            let ds = file.dataset(name).unwrap();
            (
                ds.read::<i32>().unwrap(),
                ds.read_slice::<i32, _>((5..90, 3..30)).unwrap(),
            )
        })
        .collect::<Vec<_>>();

    H5TSset_internal_threads(4).unwrap();
    for (name, (full, slice)) in names.iter().zip(&serial) {
        let ds = file.dataset(name).unwrap();
        assert_eq!(&ds.read::<i32>().unwrap(), full, "{name} full read");
        assert_eq!(
            &ds.read_slice::<i32, _>((5..90, 3..30)).unwrap(),
            slice,
            "{name} slice"
        );
        let mut access = DatasetAccess::new();
        access.set_io_threads(false);
        assert!(!access.io_threads());
        assert_eq!(
            &ds.read_with_access::<i32>(&access).unwrap(),
            full,
            "{name} io_threads off"
        );
    }

    // A corrupt chunk fails the threaded read; the other chunks still finish.
    let bytes = std::fs::read(&path).unwrap();
    let ds = file.dataset("fletcher").unwrap();
    let addr = ds.chunk_info(3).unwrap().addr as usize;
    drop(file);
    let mut corrupt = bytes.clone();
    corrupt[addr] ^= 0xff;
    let corrupt_path = dir.path().join("corrupt.h5");
    std::fs::write(&corrupt_path, corrupt).unwrap();
    let file = File::open(&corrupt_path).unwrap();
    let err = file.dataset("fletcher").unwrap().read::<i32>().unwrap_err();
    assert!(err.to_string().to_lowercase().contains("fletcher"), "{err}");

    // 0 and 1 both disable internal threading.
    H5TSset_internal_threads(1).unwrap();
    assert_eq!(hdf5_pure_rust::engine::threading::H5TS_pool_threads(), 0);
    H5TSset_internal_threads(0).unwrap();
    assert_eq!(hdf5_pure_rust::engine::threading::H5TS_pool_threads(), 0);
}
