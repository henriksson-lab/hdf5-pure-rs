use hdf5_pure_rust::{File, MutableFile};
use std::process::Command;

#[test]
fn native_dataspaces_use_the_file_length_width() {
    let dir = tempfile::tempdir().unwrap();
    let produced = Command::new("python3")
        .args([
            "-c",
            r#"import os
import pathlib
import sys
import h5py
import numpy as np

root = pathlib.Path(sys.argv[1])
formats = [(2, 2, False), (2, 2, True), (4, 4, False), (4, 4, True),
           (8, 4, True), (4, 8, True), (8, 8, True)]
for address_size, length_size, modern in formats:
    path = root / f"{address_size}-{length_size}-{int(modern)}.h5"
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_sizes(address_size, length_size)
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    if modern:
        fapl.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_V110)
    image = h5py.h5f.create(os.fsencode(path), h5py.h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl)
    width_max = (1 << (length_size * 8)) - 1
    with h5py.File(image) as f:
        grid = np.arange(12, dtype=">i4").reshape((3, 4))
        f.create_dataset("plain", data=grid)
        f.create_dataset("plain_fill", shape=(3, 4), dtype=">i4", fillvalue=31)
        f.create_dataset("bounded", data=grid, chunks=(2, 2), maxshape=(3, 5))
        f.create_dataset("resize", data=np.array([7, 8, 9], dtype=">i4"),
                         chunks=(2,), maxshape=(7,), fillvalue=-3)
        f.create_dataset("maximum", shape=(1,), maxshape=(width_max,), dtype="u1", fillvalue=17)
        if not modern or length_size == 8:
            data = np.arange(6, dtype="u1").reshape((2, 3))
            f.create_dataset("extendible", data=data, chunks=(1, 1), maxshape=(2, None))
    with h5py.File(path, "r") as f:
        np.testing.assert_array_equal(f["plain"][:], grid)
        assert f["plain_fill"].id.get_storage_size() == 0
        np.testing.assert_array_equal(f["bounded"][:], grid)
        assert f["bounded"].maxshape == (3, 5)
        limit = None if length_size == 8 else width_max
        assert f["maximum"].maxshape == (limit,)
        if "extendible" in f:
            assert f["extendible"].maxshape == (2, limit)
            np.testing.assert_array_equal(f["extendible"][:], data)
"#,
        ])
        .arg(dir.path())
        .output()
        .unwrap();
    if !produced.status.success() {
        let stderr = String::from_utf8_lossy(&produced.stderr);
        if stderr.contains("No module named 'h5py'") || stderr.contains("No module named 'numpy'") {
            return;
        }
        panic!("h5py dataspace width fixture failed: {stderr}");
    }

    let grid: Vec<i32> = (0..12).collect();
    for (address_size, length_size, modern) in [
        (2, 2, false),
        (2, 2, true),
        (4, 4, false),
        (4, 4, true),
        (8, 4, true),
        (4, 8, true),
        (8, 8, true),
    ] {
        let path = dir.path().join(format!(
            "{address_size}-{length_size}-{}.h5",
            u8::from(modern)
        ));
        let file = File::open(&path).unwrap();
        let plain = file.dataset("plain").unwrap();
        assert_eq!(plain.shape().unwrap(), [3, 4]);
        assert_eq!(plain.read::<i32>().unwrap(), grid);
        assert_eq!(
            file.dataset("plain_fill")
                .unwrap()
                .read_slice::<i32, _>((1..3, 2..4))
                .unwrap(),
            [31; 4]
        );
        let bounded = file.dataset("bounded").unwrap();
        assert_eq!(bounded.info().unwrap().dataspace.max_dims.unwrap(), [3, 5]);
        assert_eq!(bounded.read::<i32>().unwrap(), grid);
        // All-ones of the length width is H5S_UNLIMITED truncated by
        // libhdf5's encoder; we read it back as unlimited (libhdf5 reports
        // a finite 2^n-1, and then can't use extensible chunk indexes).
        let unlimited = u64::MAX;
        let maximum = file.dataset("maximum").unwrap();
        assert_eq!(
            maximum.info().unwrap().dataspace.max_dims.unwrap(),
            [unlimited]
        );
        assert_eq!(maximum.read::<u8>().unwrap(), [17]);
        if !modern || length_size == 8 {
            let extendible = file.dataset("extendible").unwrap();
            assert_eq!(
                extendible.info().unwrap().dataspace.max_dims.unwrap(),
                [2, unlimited]
            );
            assert_eq!(extendible.read::<u8>().unwrap(), [0, 1, 2, 3, 4, 5]);
        }
        // Open datasets keep the file open (read-only); libhdf5 refuses a
        // read-write open of a file that is open read-only.
        drop((plain, bounded, maximum, file));
        {
            let mut file = MutableFile::open_rw(&path).unwrap();
            file.resize_dataset("resize", &[5])
                .unwrap_or_else(|err| panic!("resize {} failed: {err}", path.display()));
        }
        let file = File::open(path).unwrap();
        let resized = file.dataset("resize").unwrap();
        assert_eq!(resized.shape().unwrap(), [5]);
        assert_eq!(resized.read::<i32>().unwrap(), [7, 8, 9, -3, -3]);
    }

    let verified = Command::new("python3")
        .args([
            "-c",
            r#"import pathlib
import sys
import h5py

for path in pathlib.Path(sys.argv[1]).glob("*.h5"):
    with h5py.File(path, "r") as f:
        d = f["resize"]
        assert d.shape == (5,) and d.maxshape == (7,)
        assert d[:].tolist() == [7, 8, 9, -3, -3]
"#,
        ])
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(
        verified.status.success(),
        "h5py could not reopen resized narrow dataspace: {}",
        String::from_utf8_lossy(&verified.stderr)
    );
}
