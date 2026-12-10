//! Chunked datasets written one chunk at a time (`ChunkedDatasetStream`),
//! character-array attributes and reopened groups, read back by this crate
//! and, when installed, by h5dump and h5py (libhdf5).

use hdf5_pure_rust::{
    ChunkIndexChoice, ChunkedDatasetStream, File, HeaderStyle, Result, WritableFile,
};

fn external_check(path: &std::path::Path, script: &str) {
    if let Ok(out) = std::process::Command::new("h5dump")
        .arg("-H")
        .arg(path)
        .output()
    {
        assert!(
            out.status.success(),
            "h5dump failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let out = std::process::Command::new("python3")
        .arg("-c")
        .arg(format!(
            "import sys\ntry:\n    import h5py, numpy as np\nexcept ImportError:\n    print('OK'); sys.exit(0)\n\
             f = h5py.File(sys.argv[1], 'r')\n{script}\nf.close()\nprint('OK')"
        ))
        .arg(path)
        .output();
    if let Ok(out) = out {
        assert!(
            out.status.success() && String::from_utf8_lossy(&out.stdout).contains("OK"),
            "h5py check failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// Value at element (z, y, x) of the test volume.
fn value(z: u64, y: u64, x: u64) -> u16 {
    (z * 1000 + y * 31 + x * 7) as u16
}

/// Write a `shape` volume with `chunk` chunks, padding edge chunks with
/// 0xFFFF, in reverse chunk order (the stream must not depend on order).
fn write_volume(
    file: &mut WritableFile,
    parent: &str,
    name: &str,
    shape: [u64; 3],
    chunk: [u64; 3],
    index: ChunkIndexChoice,
) -> Result<()> {
    let mut stream = ChunkedDatasetStream::new::<u16>(parent, name, &shape, &chunk)?
        .deflate(3)
        .shuffle()
        .chunk_index(index);
    let mut origins = Vec::new();
    for z in (0..shape[0]).step_by(chunk[0] as usize) {
        for y in (0..shape[1]).step_by(chunk[1] as usize) {
            for x in (0..shape[2]).step_by(chunk[2] as usize) {
                origins.push([z, y, x]);
            }
        }
    }
    origins.reverse();
    for origin in origins {
        let mut data = Vec::with_capacity((chunk[0] * chunk[1] * chunk[2]) as usize);
        for dz in 0..chunk[0] {
            for dy in 0..chunk[1] {
                for dx in 0..chunk[2] {
                    let (z, y, x) = (origin[0] + dz, origin[1] + dy, origin[2] + dx);
                    data.push(if z < shape[0] && y < shape[1] && x < shape[2] {
                        value(z, y, x)
                    } else {
                        0xFFFF
                    });
                }
            }
        }
        // Exercise both paths: encode separately, and encode-and-write.
        if origin[2] % (2 * chunk[2]) == 0 {
            let payload = stream.encode_chunk(&data)?;
            stream.write_encoded_chunk(file, &origin, &payload)?;
        } else {
            stream.write_chunk(file, &origin, &data)?;
        }
    }
    stream.finish(file)
}

fn expected(shape: [u64; 3]) -> Vec<u16> {
    let mut out = Vec::new();
    for z in 0..shape[0] {
        for y in 0..shape[1] {
            for x in 0..shape[2] {
                out.push(value(z, y, x));
            }
        }
    }
    out
}

#[test]
fn streamed_chunks_round_trip_with_both_indexes() -> Result<()> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stream.h5");
    let shape = [5u64, 37, 29];
    let chunk = [2u64, 8, 8];
    {
        let mut file = WritableFile::create(&path)?;
        file.create_groups("/a/b")?;
        write_volume(
            &mut file,
            "/a/b",
            "auto",
            shape,
            chunk,
            ChunkIndexChoice::Auto,
        )?;
        write_volume(
            &mut file,
            "/a/b",
            "btree",
            shape,
            chunk,
            ChunkIndexChoice::BTreeV1,
        )?;
        file.close()?;
    }
    let file = File::open(&path)?;
    for name in ["auto", "btree"] {
        let ds = file.dataset(&format!("/a/b/{name}"))?;
        assert_eq!(ds.read::<u16>()?, expected(shape), "{name}");
    }
    external_check(
        &path,
        "e = np.array([[[(z*1000+y*31+x*7) % 65536 for x in range(29)] for y in range(37)] for z in range(5)], dtype=np.uint16)\n\
         for n in ('auto', 'btree'):\n    d = f['a/b/' + n]\n    assert d.chunks == (2, 8, 8), d.chunks\n    assert d.compression == 'gzip'\n    assert (d[()] == e).all(), n",
    );
    Ok(())
}

#[test]
fn btree_v1_index_spans_several_levels() -> Result<()> {
    // 18 * 16 * 16 = 4608 chunks: more than 64 * 64, so the B-tree needs a
    // root on level 2.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("deep.h5");
    let shape = [18u64, 16, 16];
    let chunk = [1u64, 1, 1];
    {
        let mut file = WritableFile::create(&path)?;
        write_volume(
            &mut file,
            "/",
            "deep",
            shape,
            chunk,
            ChunkIndexChoice::BTreeV1,
        )?;
        file.close()?;
    }
    let file = File::open(&path)?;
    assert_eq!(file.dataset("deep")?.read::<u16>()?, expected(shape));
    external_check(
        &path,
        "d = f['deep'][()]\nassert d.shape == (18, 16, 16)\nassert int(d[17, 15, 15]) == (17*1000 + 15*31 + 15*7) % 65536\n\
         assert int(d[3, 2, 1]) == 3*1000 + 2*31 + 7\nassert f['deep'][9, 4:8, 3].tolist() == [9000+y*31+21 for y in range(4, 8)]",
    );
    Ok(())
}

#[test]
fn unwritten_chunks_read_as_zero() -> Result<()> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sparse.h5");
    for index in [ChunkIndexChoice::Auto, ChunkIndexChoice::BTreeV1] {
        {
            let mut file = WritableFile::create(&path)?;
            let mut stream = ChunkedDatasetStream::new::<f32>("/", "s", &[4, 4], &[2, 2])?
                .deflate(1)
                .chunk_index(index);
            stream.write_chunk(&mut file, &[2, 2], &[1.0f32, 2.0, 3.0, 4.0])?;
            assert!(stream
                .write_chunk(&mut file, &[2, 2], &[0.0f32; 4])
                .is_err());
            assert!(stream
                .write_chunk(&mut file, &[1, 0], &[0.0f32; 4])
                .is_err());
            assert!(stream.write_chunk(&mut file, &[0, 0], &[0u16; 4]).is_err());
            stream.finish(&mut file)?;
            file.close()?;
        }
        let file = File::open(&path)?;
        let data = file.dataset("s")?.read::<f32>()?;
        assert_eq!(
            data,
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 3.0, 4.0]
        );
    }
    Ok(())
}

#[test]
fn char_array_attributes_on_root_and_reopened_groups() -> Result<()> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("attrs.h5");
    {
        let mut file = WritableFile::create(&path)?;
        file.add_char_array_attr("Version", "5.5.0")?;
        file.add_attr_array::<u32>("Count", &[1])?;
        file.create_groups("/Info/Image")?;
        file.group("/Info/Image")?
            .add_char_array_attr("Unit", "um")?;
        assert!(file.group("/Missing").is_err());
        assert!(file.add_char_array_attr("Empty", "").is_err());
        // Attributes added after other objects were written still land.
        let mut stream = ChunkedDatasetStream::new::<u8>("/Info", "d", &[2], &[2])?;
        stream.write_chunk(&mut file, &[0], &[1u8, 2])?;
        stream.finish(&mut file)?;
        file.group("/Info/Image")?
            .add_char_array_attr("X", "1024")?;
        file.close()?;
    }
    let file = File::open(&path)?;
    let attr = file.attr("Version")?;
    assert_eq!(attr.shape(), &[5]);
    external_check(
        &path,
        "a = f.attrs['Version']\nassert a.dtype == np.dtype('S1'), a.dtype\nassert b''.join(a.tolist()) == b'5.5.0'\n\
         t = h5py.h5a.open(f.id, b'Version').get_type()\nassert t.get_size() == 1 and t.get_strpad() == h5py.h5t.STR_NULLTERM\n\
         assert b''.join(f['Info/Image'].attrs['Unit'].tolist()) == b'um'\nassert b''.join(f['Info/Image'].attrs['X'].tolist()) == b'1024'\n\
         assert f.attrs['Count'].tolist() == [1]\nassert f['Info/d'][()].tolist() == [1, 2]",
    );
    Ok(())
}

#[test]
fn libhdf5_header_style_round_trips() -> Result<()> {
    let dir = tempfile::tempdir().unwrap();
    for (label, style) in [
        ("default", HeaderStyle::default()),
        ("libhdf5", HeaderStyle::libhdf5()),
    ] {
        let path = dir.path().join(format!("{label}.h5"));
        {
            let mut file = WritableFile::create_with_style(&path, style)?;
            file.create_groups("/Info/Image")?;
            file.group("/Info/Image")?
                .add_char_array_attr("Unit", "um")?;
            let mut stream = ChunkedDatasetStream::new::<u16>("/Info", "d", &[4, 4], &[2, 2])?
                .chunk_index(ChunkIndexChoice::BTreeV1);
            for (z, y) in [(0, 0), (0, 2), (2, 0), (2, 2)] {
                stream.write_chunk(&mut file, &[z, y], &[z as u16, y as u16, 1, 2])?;
            }
            stream.finish(&mut file)?;
            file.add_char_array_attr("Version", "5.5.0")?;
            file.close()?;
        }
        let file = File::open(&path)?;
        assert_eq!(file.attr("Version")?.shape(), &[5]);
        external_check(
            &path,
            "assert b''.join(f.attrs['Version'].tolist()) == b'5.5.0'\n\
             assert b''.join(f['Info/Image'].attrs['Unit'].tolist()) == b'um'\n\
             assert f['Info/d'][()].tolist() == [[0, 0, 0, 2], [1, 2, 1, 2], [2, 0, 2, 2], [1, 2, 1, 2]]",
        );
    }
    Ok(())
}
