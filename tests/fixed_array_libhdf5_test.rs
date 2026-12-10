//! Fixed-array chunk indexes against libhdf5 (h5py with 1.10+ format bounds,
//! where libhdf5 picks a fixed array for fixed maximum dimensions,
//! H5D__chunk_construct, H5Dchunk.c:1033-1038): unpaged and paged
//! (> 1024 elements, H5D_FARRAY_MAX_DBLK_PAGE_NELMTS_BITS = 10) indexes,
//! filtered and unfiltered, maximum dimensions larger than the current
//! ones, and growth within the maximum. Files written by libhdf5 are read
//! here; files written here are read back by libhdf5 bit-exact and their
//! `h5dump -H -p` output compared. Skipped when python3/h5py is missing.

use std::path::Path;
use std::process::Command;

use hdf5_pure_rust::format::messages::data_layout::ChunkIndexType;
use hdf5_pure_rust::{File, MutableFile, WritableFile};

/// (name, shape, max shape, chunk, gzip level)
type Case = (
    &'static str,
    &'static [u64],
    &'static [u64],
    &'static [u64],
    Option<u32>,
);

const CASES: &[Case] = &[
    ("fa2d", &[4, 6], &[4, 8], &[2, 2], None),
    ("fa2d_gz", &[4, 6], &[4, 8], &[2, 2], Some(4)),
    ("fa_eqmax", &[10, 12], &[10, 12], &[3, 5], None),
    ("paged1d", &[3000], &[4100], &[1], None),
    ("paged1d_gz", &[3000], &[4100], &[2], Some(4)),
    ("paged2d", &[40, 60], &[64, 64], &[1, 2], None),
    ("paged2d_gz", &[40, 60], &[64, 64], &[1, 2], Some(4)),
];

fn value(i: u64) -> i32 {
    ((i * 7 + 3) % 30011) as i32
}

fn values(shape: &[u64]) -> Vec<i32> {
    (0..shape.iter().product::<u64>()).map(value).collect()
}

fn python(script: &str, args: &[&Path]) -> Option<String> {
    let mut command = Command::new("python3");
    command.arg("-c").arg(script);
    for arg in args {
        command.arg(arg);
    }
    let out = command.output().ok()?;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    if stdout.contains("NO_H5PY") {
        return None;
    }
    assert!(
        out.status.success(),
        "python failed: {}\n{stdout}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(stdout)
}

const PY_PRELUDE: &str = "import sys\n\
try:\n    import h5py, numpy as np\nexcept ImportError:\n    print('NO_H5PY'); sys.exit(0)\n\
def values(shape):\n    n = int(np.prod(shape))\n    return ((np.arange(n, dtype=np.int64) * 7 + 3) % 30011).astype('<i4').reshape(shape)\n";

fn py_tuple(dims: &[u64]) -> String {
    let items: Vec<String> = dims.iter().map(u64::to_string).collect();
    format!("({},)", items.join(", "))
}

fn cases_py() -> String {
    let mut out = String::from("CASES = [\n");
    for (name, shape, max, chunk, gzip) in CASES {
        out.push_str(&format!(
            "    ('{name}', {}, {}, {}, {}),\n",
            py_tuple(shape),
            py_tuple(max),
            py_tuple(chunk),
            gzip.map_or("None".to_string(), |g| g.to_string())
        ));
    }
    out.push_str("]\n");
    out
}

fn h5dump_header(path: &Path) -> Option<String> {
    let out = Command::new("h5dump")
        .arg("-H")
        .arg("-p")
        .arg(path)
        .output()
        .ok()?;
    assert!(out.status.success(), "h5dump failed on {}", path.display());
    let text = String::from_utf8_lossy(&out.stdout);
    Some(
        text.lines()
            .skip(1) // file name
            .filter(|line| !line.contains("OFFSET"))
            // Compressed sizes depend on the zlib implementation.
            .map(|line| {
                if line.contains("COMPRESSION)") {
                    "SIZE (compressed)".to_string()
                } else {
                    line.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

#[test]
fn libhdf5_fixed_arrays_read_here_and_ours_read_by_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let theirs = dir.path().join("libhdf5.h5");
    let ours = dir.path().join("ours.h5");

    // libhdf5 writes every case, plus one grown within its maximum.
    let script = format!(
        "{PY_PRELUDE}{}\
f = h5py.File(sys.argv[1], 'w', libver=('v110', 'latest'))\n\
for name, shape, maxshape, chunks, gzip in CASES:\n    \
kw = dict(compression='gzip', compression_opts=gzip) if gzip else {{}}\n    \
d = f.create_dataset(name, shape=shape, maxshape=maxshape, chunks=chunks, dtype='<i4', fillvalue=-7, **kw)\n    \
d[...] = values(shape)\n\
g = f.create_dataset('grown', shape=(4, 4), maxshape=(4, 8), chunks=(2, 2), dtype='<i4', fillvalue=-7)\n\
g[...] = values((4, 4))\n\
g.resize((4, 8))\n\
g[:, 4:] = values((4, 4)) + 100\n\
f.close()\n\
print('OK')\n",
        cases_py()
    );
    let Some(_) = python(&script, &[&theirs]) else {
        return;
    };

    let file = File::open(&theirs).unwrap();
    for (name, shape, _, _, _) in CASES {
        let ds = file.dataset(name).unwrap();
        assert_eq!(
            ds.info().unwrap().layout.chunk_index_type,
            Some(ChunkIndexType::FixedArray),
            "{name}"
        );
        assert_eq!(
            ds.read::<i32>().unwrap(),
            values(shape),
            "{name} read from libhdf5's file"
        );
    }
    let grown = file.dataset("grown").unwrap();
    let mut expected = Vec::new();
    for row in 0..4u64 {
        expected.extend((0..4).map(|c| value(row * 4 + c)));
        expected.extend((0..4).map(|c| value(row * 4 + c) + 100));
    }
    assert_eq!(
        grown.read::<i32>().unwrap(),
        expected,
        "grown read from libhdf5's file"
    );

    // The same datasets written here.
    {
        let mut f = WritableFile::create(&ours).unwrap();
        for (name, shape, max, chunk, gzip) in CASES {
            let mut builder = f
                .new_dataset_builder(name)
                .shape(shape)
                .max_shape(max)
                .chunk(chunk)
                .fill_value(-7_i32);
            if let Some(level) = gzip {
                builder = builder.deflate(*level);
            }
            builder.write(&values(shape)).unwrap();
        }
        f.new_dataset_builder("grown")
            .shape(&[4, 4])
            .max_shape(&[4, 8])
            .chunk(&[2, 2])
            .fill_value(-7_i32)
            .write(&values(&[4, 4]))
            .unwrap();
        f.flush().unwrap();
    }
    {
        // Grow within the maximum and write the new chunks.
        let mut mf = MutableFile::open_rw(&ours).unwrap();
        mf.resize_dataset("grown", &[4, 8]).unwrap();
        for (r, c) in [(0u64, 4u64), (0, 6), (2, 4), (2, 6)] {
            let chunk: Vec<u8> = [(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)]
                .iter()
                .flat_map(|&(rr, cc)| (value(rr * 4 + cc - 4) + 100).to_le_bytes())
                .collect();
            mf.write_chunk("grown", &[r, c], &chunk).unwrap();
        }
    }
    let file = File::open(&ours).unwrap();
    for (name, _, _, _, _) in CASES {
        assert_eq!(
            file.dataset(name)
                .unwrap()
                .info()
                .unwrap()
                .layout
                .chunk_index_type,
            Some(ChunkIndexType::FixedArray),
            "{name} written here"
        );
    }
    assert_eq!(
        file.dataset("grown").unwrap().read::<i32>().unwrap(),
        expected
    );

    // libhdf5 reads ours bit-exact.
    let check = format!(
        "{PY_PRELUDE}{}\
f = h5py.File(sys.argv[1], 'r')\n\
for name, shape, maxshape, chunks, gzip in CASES:\n    \
d = f[name]\n    \
assert d.shape == shape and d.maxshape == maxshape and d.chunks == chunks, name\n    \
assert d.compression == ('gzip' if gzip else None), name\n    \
a = d[...]\n    \
assert a.dtype == np.dtype('<i4') and a.tobytes() == values(shape).tobytes(), name\n\
g = f['grown'][...]\n\
e = np.concatenate([values((4, 4)), values((4, 4)) + 100], axis=1)\n\
assert g.tobytes() == e.astype('<i4').tobytes(), (g, e)\n\
f.close()\n\
print('OK')\n",
        cases_py()
    );
    python(&check, &[&ours]).unwrap();

    // Same headers as libhdf5's file.
    if let (Some(a), Some(b)) = (h5dump_header(&theirs), h5dump_header(&ours)) {
        assert_eq!(a, b, "h5dump -H -p differs between libhdf5's file and ours");
    }
}

/// (name, shape, max shape (u64::MAX = unlimited), chunk, gzip, early allocation)
type IndexCase = (
    &'static str,
    &'static [u64],
    &'static [u64],
    &'static [u64],
    bool,
    bool,
);

const U: u64 = u64::MAX;
const INDEX_CASES: &[IndexCase] = &[
    // One unlimited dimension: extensible array (H5Dchunk.c:969-972).
    ("ea_1d", &[10], &[U], &[4], false, false),
    (
        "ea_2d_fixed_growable",
        &[6, 5],
        &[U, 9],
        &[2, 2],
        false,
        false,
    ),
    // More than one: v2 B-tree (H5Dchunk.c:992-995).
    ("bt2", &[6, 5], &[U, U], &[2, 2], false, false),
    // Fixed: single chunk only when dims == max == chunk (H5Dchunk.c:962-964).
    ("single", &[4, 6], &[4, 6], &[4, 6], false, false),
    ("single_gz", &[4, 6], &[4, 6], &[4, 6], true, false),
    ("one_chunk_growable", &[3], &[5], &[5], false, false),
    // Early allocation without filters: implicit (H5Dchunk.c:1024-1030).
    ("implicit", &[6, 5], &[8, 5], &[2, 2], false, true),
    ("early_gz_fa", &[6, 5], &[8, 5], &[2, 2], true, true),
    // Otherwise a fixed array (H5Dchunk.c:1033-1038).
    ("fa_growable", &[6, 5], &[8, 5], &[2, 2], false, false),
    ("fa_equal", &[6, 5], &[6, 5], &[2, 2], false, false),
];

#[test]
fn chunks_larger_than_a_fixed_maximum_are_rejected_as_in_libhdf5() {
    // H5D__chunk_construct, H5Dchunk.c:1076-1084.
    let dir = tempfile::tempdir().unwrap();
    let mut f = WritableFile::create(dir.path().join("reject.h5")).unwrap();
    let err = f
        .new_dataset_builder("d")
        .shape(&[3])
        .chunk(&[5])
        .write(&[1_i32, 2, 3])
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("chunk size must be <= maximum dimension size"),
        "{err}"
    );
}

#[test]
fn chunk_index_choice_matches_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let theirs = dir.path().join("libhdf5_index.h5");
    let ours = dir.path().join("ours_index.h5");
    let mut cases = String::from("CASES = [\n");
    for (name, shape, max, chunk, gzip, early) in INDEX_CASES {
        let max_py: Vec<String> = max
            .iter()
            .map(|&m| if m == U { "None".into() } else { m.to_string() })
            .collect();
        cases.push_str(&format!(
            "    ('{name}', {}, ({},), {}, {}, {}),\n",
            py_tuple(shape),
            max_py.join(", "),
            py_tuple(chunk),
            if *gzip { "True" } else { "False" },
            if *early { "True" } else { "False" },
        ));
    }
    cases.push_str("]\n");
    let script = format!(
        "{PY_PRELUDE}{cases}\
f = h5py.File(sys.argv[1], 'w', libver=('v110', 'latest'))\n\
for name, shape, maxshape, chunks, gzip, early in CASES:\n    \
dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)\n    \
dcpl.set_chunk(chunks)\n    \
dcpl.set_fill_value(np.array([-7], dtype='<i4'))\n    \
if gzip: dcpl.set_deflate(4)\n    \
if early: dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)\n    \
mx = tuple(h5py.h5s.UNLIMITED if m is None else m for m in maxshape)\n    \
space = h5py.h5s.create_simple(shape, mx)\n    \
d = h5py.h5d.create(f.id, name.encode(), h5py.h5t.STD_I32LE, space, dcpl=dcpl)\n    \
d.write(h5py.h5s.ALL, h5py.h5s.ALL, values(shape))\n\
f.close()\n\
print('OK')\n"
    );
    let Some(_) = python(&script, &[&theirs]) else {
        return;
    };
    {
        let mut f = WritableFile::create(&ours).unwrap();
        for (name, shape, max, chunk, gzip, early) in INDEX_CASES {
            let mut builder = f
                .new_dataset_builder(name)
                .shape(shape)
                .max_shape(max)
                .chunk(chunk)
                .fill_value(-7_i32);
            if *gzip {
                builder = builder.deflate(4);
            }
            if *early {
                builder = builder.fill_properties(1, 2);
            }
            builder.write(&values(shape)).unwrap();
        }
        f.flush().unwrap();
    }
    let a = File::open(&theirs).unwrap();
    let b = File::open(&ours).unwrap();
    for (name, shape, _, _, _, _) in INDEX_CASES {
        let (da, db) = (a.dataset(name).unwrap(), b.dataset(name).unwrap());
        let (ia, ib) = (da.info().unwrap(), db.info().unwrap());
        assert_eq!(
            ia.layout.chunk_index_type, ib.layout.chunk_index_type,
            "{name}: libhdf5 chose {:?}, this writer {:?}",
            ia.layout.chunk_index_type, ib.layout.chunk_index_type
        );
        assert_eq!(
            da.read::<i32>().unwrap(),
            values(shape),
            "{name} (libhdf5's file)"
        );
        assert_eq!(db.read::<i32>().unwrap(), values(shape), "{name} (ours)");
    }
    let check = format!(
        "{PY_PRELUDE}{cases}\
f = h5py.File(sys.argv[1], 'r')\n\
for name, shape, maxshape, chunks, gzip, early in CASES:\n    \
assert f[name][...].tobytes() == values(shape).tobytes(), name\n\
f.close()\n\
print('OK')\n"
    );
    python(&check, &[&ours]).unwrap();
    if let (Some(x), Some(y)) = (h5dump_header(&theirs), h5dump_header(&ours)) {
        assert_eq!(x, y, "h5dump -H -p differs");
    }
}

/// (name, shape, max shape (u64::MAX = unlimited), chunk, gzip)
type EaCase = (
    &'static str,
    &'static [u64],
    &'static [u64],
    &'static [u64],
    Option<u32>,
);

const EA_CASES: &[EaCase] = &[
    // Elements in the index block only.
    ("ea_tiny", &[3], &[U], &[1], None),
    // Index-block data blocks and super blocks.
    ("ea_mid", &[700], &[U], &[1], None),
    ("ea_mid_gz", &[700], &[U], &[1], Some(4)),
    // Past 131,060 elements: super blocks with paged data blocks.
    ("ea_paged", &[140_000], &[U], &[1], None),
    ("ea_paged_gz", &[140_000], &[U], &[1], Some(4)),
    // Unlimited dimension not first, and a growable fixed dimension
    // (swizzled maximum grid).
    ("ea_2d", &[6, 40], &[9, U], &[2, 3], None),
];

/// Creation parameters and statistics of an extensible-array header
/// (H5EA__cache_hdr_serialize): everything but the index block address.
fn ea_header_fields(path: &Path, addr: u64) -> Vec<u64> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).unwrap();
    f.seek(SeekFrom::Start(addr)).unwrap();
    let mut buf = [0u8; 12 + 6 * 8];
    f.read_exact(&mut buf).unwrap();
    assert_eq!(&buf[..4], b"EAHD");
    let mut out: Vec<u64> = buf[4..12].iter().map(|&b| u64::from(b)).collect();
    for i in 0..6 {
        out.push(u64::from_le_bytes(
            buf[12 + 8 * i..20 + 8 * i].try_into().unwrap(),
        ));
    }
    out
}

#[test]
fn extensible_arrays_match_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let theirs = dir.path().join("libhdf5_ea.h5");
    let ours = dir.path().join("ours_ea.h5");
    let mut cases = String::from("CASES = [\n");
    for (name, shape, max, chunk, gzip) in EA_CASES {
        let max_py: Vec<String> = max
            .iter()
            .map(|&m| if m == U { "None".into() } else { m.to_string() })
            .collect();
        cases.push_str(&format!(
            "    ('{name}', {}, ({},), {}, {}),\n",
            py_tuple(shape),
            max_py.join(", "),
            py_tuple(chunk),
            gzip.map_or("None".to_string(), |g| g.to_string())
        ));
    }
    cases.push_str("]\n");
    let script = format!(
        "{PY_PRELUDE}{cases}\
f = h5py.File(sys.argv[1], 'w', libver=('v110', 'latest'))\n\
for name, shape, maxshape, chunks, gzip in CASES:\n    \
kw = dict(compression='gzip', compression_opts=gzip) if gzip else {{}}\n    \
d = f.create_dataset(name, shape=shape, maxshape=maxshape, chunks=chunks, dtype='<i4', fillvalue=-7, **kw)\n    \
d[...] = values(shape)\n\
f.close()\n\
print('OK')\n"
    );
    let Some(_) = python(&script, &[&theirs]) else {
        return;
    };
    {
        let mut f = WritableFile::create(&ours).unwrap();
        for (name, shape, max, chunk, gzip) in EA_CASES {
            let mut builder = f
                .new_dataset_builder(name)
                .shape(shape)
                .max_shape(max)
                .chunk(chunk)
                .fill_value(-7_i32);
            if let Some(level) = gzip {
                builder = builder.deflate(*level);
            }
            builder.write(&values(shape)).unwrap();
        }
        f.flush().unwrap();
    }
    let a = File::open(&theirs).unwrap();
    let b = File::open(&ours).unwrap();
    for (name, shape, _, _, _) in EA_CASES {
        let (da, db) = (a.dataset(name).unwrap(), b.dataset(name).unwrap());
        let (ia, ib) = (da.info().unwrap(), db.info().unwrap());
        assert_eq!(
            ia.layout.chunk_index_type,
            Some(ChunkIndexType::ExtensibleArray),
            "{name}"
        );
        assert_eq!(
            ib.layout.chunk_index_type,
            Some(ChunkIndexType::ExtensibleArray),
            "{name}"
        );
        assert_eq!(
            da.read::<i32>().unwrap(),
            values(shape),
            "{name} (libhdf5's file)"
        );
        assert_eq!(db.read::<i32>().unwrap(), values(shape), "{name} (ours)");
        // Creation parameters (H5Dchunk.c:977-982) and statistics:
        // the same blocks and pages exist in both files.
        let fa = ea_header_fields(&theirs, ia.layout.chunk_index_addr.unwrap());
        let fb = ea_header_fields(&ours, ib.layout.chunk_index_addr.unwrap());
        assert_eq!(
            fa, fb,
            "{name}: extensible-array header (cparams, stats) differs"
        );
    }
    let check = format!(
        "{PY_PRELUDE}{cases}\
f = h5py.File(sys.argv[1], 'r')\n\
for name, shape, maxshape, chunks, gzip in CASES:\n    \
assert f[name][...].tobytes() == values(shape).tobytes(), name\n\
f.close()\n\
print('OK')\n"
    );
    python(&check, &[&ours]).unwrap();
    if let (Some(x), Some(y)) = (h5dump_header(&theirs), h5dump_header(&ours)) {
        assert_eq!(x, y, "h5dump -H -p differs");
    }
}
