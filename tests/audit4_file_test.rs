//! File- and property-level behaviour checked against libhdf5/h5py.

use hdf5_pure_rust::File;

#[test]
fn chunk_dims_exclude_the_v4_element_size_dimension() {
    // h5py (libver latest, v4 layout) reports chunks (2, 3) for this i32
    // dataset; the stored layout also holds the element size (4).
    let file = File::open("tests/data/hdf5_ref/v4_extensible_array_2d_unlimited_edges.h5").unwrap();
    let dataset = file.dataset("extensible_array_2d_unlimited_edges").unwrap();
    assert_eq!(dataset.chunk().unwrap(), Some(vec![2, 3]));
    let mut dims = Vec::new();
    assert!(dataset.chunk_into(&mut dims).unwrap());
    assert_eq!(dims, [2, 3]);
    assert_eq!(dataset.create_plist().unwrap().chunk_dims, Some(vec![2, 3]));

    // A v3 layout already strips it.
    let file = File::open("tests/data/datasets_v0.h5").unwrap();
    assert_eq!(
        file.dataset("chunked").unwrap().chunk().unwrap(),
        Some(vec![10])
    );
}

#[test]
fn group_members_come_in_name_order_like_libhdf5() {
    // h5py/h5ls list compact (header order) and dense (hash order) groups
    // by name.
    let file = File::open("tests/data/hdf5_ref/audit4_link_name_order.h5").unwrap();
    assert_eq!(
        file.group("compact").unwrap().member_names().unwrap(),
        ["Mid", "_x", "alpha", "beta", "zeta"]
    );
    let expected = "n013807,n015882,n068711,n136758,n157932,n158987,n201058,n243187,n245713,n249523,n271952,n387926,n408878,n416425,n492025,n493107,n497081,n499492,n548595,n567252,n570665,n576330,n577539,n609067,n621429,n633256,n635017,n656115,n665699,n670111,n704025,n751984,n777258,n877093,n878149,n902847,n910211,n952965,n960437,n970808";
    let dense = file.group("dense").unwrap();
    assert_eq!(dense.member_names().unwrap().join(","), expected);
    let linked: Vec<String> = dense.links().unwrap().into_iter().map(|l| l.name).collect();
    assert_eq!(linked.join(","), expected);
}

/// Rewrite the v0 base file so the root group's v1 object header continues
/// through `n` one-message continuation chunks of 24 bytes each (the audit's
/// `mk_contchain.py`). With `loop_back`, the last continuation points at the
/// first chunk again instead of a terminating null message.
fn continuation_chain_file(n: usize, loop_back: bool) -> Vec<u8> {
    let mut d = std::fs::read("tests/data/hdf5_ref/audit4_contchain_base_v0.h5").unwrap();
    let root = u64::from_le_bytes(d[64..72].try_into().unwrap()) as usize;
    let stab = d[root + 16..root + 16 + 24].to_vec();
    while d.len() % 8 != 0 {
        d.push(0);
    }
    let header = d.len() as u64;
    let chain0 = header + 16 + 48;
    let cont = |addr: u64| {
        let mut m = Vec::with_capacity(24);
        m.extend_from_slice(&0x10u16.to_le_bytes());
        m.extend_from_slice(&16u16.to_le_bytes());
        m.extend_from_slice(&[0; 4]);
        m.extend_from_slice(&addr.to_le_bytes());
        m.extend_from_slice(&24u64.to_le_bytes());
        m
    };
    let nmsgs = (n + 2).min(65535) as u16;
    d.extend_from_slice(&[1, 0]);
    d.extend_from_slice(&nmsgs.to_le_bytes());
    d.extend_from_slice(&1u32.to_le_bytes());
    d.extend_from_slice(&48u32.to_le_bytes());
    d.extend_from_slice(&[0; 4]);
    d.extend_from_slice(&stab);
    d.extend_from_slice(&cont(chain0));
    for i in 1..n {
        d.extend_from_slice(&cont(chain0 + 24 * i as u64));
    }
    if loop_back {
        d.extend_from_slice(&cont(chain0));
    } else {
        d.extend_from_slice(&[0; 24]);
    }
    let eof = d.len() as u64;
    d[40..48].copy_from_slice(&eof.to_le_bytes());
    d[64..72].copy_from_slice(&header.to_le_bytes());
    d
}

#[test]
fn long_object_header_continuation_chain_is_read_in_linear_time() {
    // libhdf5 (`h5ls -r`) reads a 65 000-chunk chain in 0.2 s; the overlap
    // check used to compare each chunk with every earlier one.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chain.h5");
    std::fs::write(&path, continuation_chain_file(20_000, false)).unwrap();
    let file = File::open(&path).unwrap();
    assert_eq!(file.member_names().unwrap(), ["g"]);
    assert!(file.group("g").unwrap().member_names().unwrap().is_empty());

    // A continuation back into an already-read chunk is still rejected.
    std::fs::write(&path, continuation_chain_file(100, true)).unwrap();
    let err = File::open(&path)
        .and_then(|file| file.member_names())
        .unwrap_err();
    assert!(err.to_string().contains("overlaps"), "{err}");
}
