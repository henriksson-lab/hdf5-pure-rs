# Upstream sync plan: 62701c4 → HDFGroup/hdf5 `develop`

Status: done (2026-12-21). All 291 commits in range are accounted for in
`analysis/upstream_sync.md` (27 ported, 3 already present, 261 N/A). Results
per phase are below. A follow-up sync `e31c05781f → 0419178bd24` (2026-12-30,
13 commits: 2 ported, 2 already present, 9 N/A) is at the end; the crate tracks
`0419178bd24`.

## Scope

| | |
|---|---|
| Previous base | `62701c4c7977` (develop, 2026-04-10) |
| Current base | `e31c05781f` (develop, 2026-12-20, 2.4.0-dev) |
| Target | `e31c05781f` (develop tip, 2026-12-20), pinned now; re-swept at the end |
| Commits in range | 291 total, 90 touch `src/`, 50 touch `test/`, 6 touch `hl/src` |
| Not targeted | tag `2.3.0` (release branch, not an ancestor of develop). We stay on develop, as the original base was. |

The Rust crate mirrors `src/` only (no `hl/`, `tools/`, `java/`, `fortran/`, `c++/`),
so commits that touch only those directories, CMake, or docs are marked N/A, but
still listed in the tracking table so the full range is accounted for.

## Principles

1. **Translate end state, attribute per commit.** Inside a batch, translate
   `git diff 62701c4..e31c05781f -- <files/functions>` (the final code), not each
   intermediate commit. Early bugs fixed later (e.g. the threaded-read series)
   are never ported. Each upstream sha is still recorded in the tracking table
   and in the Rust commit trailer.
2. **One Rust commit per batch (or sub-batch)**, message ending with
   `Upstream: <sha> <sha> ...` so `git log --grep Upstream:` answers
   "what have we translated" next time.
3. **Faithful, not improved.** Same policy as the README: replicate libhdf5
   behavior, including new rejections of malformed files.
4. **Tests come with the code.** For every batch, port the upstream `test/`
   cases that the batch's commits added (50 commits touch `test/`) as Rust
   regression tests, plus any crafted-file fixtures from the CVE fixes.
5. **No function fusion** (see memory): new upstream helpers become separate
   Rust functions with the C name, plus a `ccc_mapping.toml` entry when the
   Rust name differs.

## Phase 0 — infrastructure (before any translation)

1. **Green baseline.** `cargo test --workspace`, record perf baselines
   (`scripts/run-read-benchmark.sh`) and tracehash state, so regressions are
   attributable.
2. **Preserve the local libhdf5 patches.** `hdf5/` has uncommitted tracehash
   instrumentation in 20 `src/` files (H5Dchunk-adjacent: H5Dbtree*, H5Dearray,
   H5Dfarray, H5HF*, H5O*, H5Z.c, H5B2cache.c, …).
   - `git -C hdf5 diff > tools/patches/libhdf5-tracehash-62701c4.patch` (replaced by the e31c05781f patch in Phase 2; still in git history)
   - Branch `hdf5/port-62701c4` holding the patch as a commit; later rebase it
     onto each batch's target sha (expect conflicts in H5Z.c, H5Dchunk.c,
     H5B2cache.c, H5Ocache.c, H5Olayout.c, H5Odtype.c).
3. **Reference build at target.** Build patched libhdf5 at `e31c05781f`
   alongside the old one, so fixtures/tracehash can compare old-C, new-C and Rust.
   Check whether the full-precision scale-offset divergence (see memory note,
   HisYFP-SPIM.h5) is fixed by `400de1dc95`/`7e2c2967e7`/`cdb13c4de9`; if so,
   drop that exception from the comparison harness.
4. **Tracking table** `analysis/upstream_sync.md`: one row per commit in the
   range (all 291), columns `sha | date | title | batch | status
   (todo/ported/merged-into/N-A) | rust commit`. Generate the rows with
   `git log --reverse --format='%h|%ad|%s' --date=short 62701c4..e31c05781f`.
5. **Impact helper** `scripts/upstream-impact.sh <sha>`: list the C functions a
   commit changes (`git show -U0 --function-context` + hunk headers), and look up each
   one in `ccc_mapping.toml`, falling back to a `grep "fn <C name>"` over `src/`. Output: C
   function → Rust file:fn, or "no Rust counterpart". This decides
   ported/N-A per commit mechanically instead of by guess.

## Phase 1 — translation batches

Order: small independent hardening first (high value, low conflict), then the
chunk/filter pipeline, then the large threading rework that sits on top of it,
then the rest. Sizes are `files, +ins, -del` in `src/`.

### B1. Metadata decode hardening (independent, small)
| sha | what | Rust area |
|---|---|---|
| 3fa6ed6e9d | validate VL datatype type on decode; file ptr in H5T_set_loc | messages/datatype.rs |
| 20f0b9564b | reject SOHM list count > list_max | engine/shared_message.rs |
| 6f70e3d276 | validate free-space section type in sinfo decode | engine/free_space.rs |
| abbb48b9cb, 76cccacb2d | harden selection decoding; free point list on failure | hl/selection.rs, dataspace |
| b7b85e7abf | CVE-2026-19025: chunk rank ≠ dataspace rank rejected at open | messages/data_layout.rs |
| 10f1af5528, a927a4210d | check ohdr message size after header decode; cont. msg leak | format/object_header |
| 07129ce4eb | validate cache load sizes before alloc (H5Centry, H5Ocont) | metadata_cache.rs, object_header |
| e170b318a1 | **removes** max cache entry size assertion (loosening) | metadata_cache.rs |
| 32ef22e1d2 | bound v2 B-tree node record count to capacity | format/btree_v2.rs |
| 91fc37c332 | NULL deref in H5HL_protect/unprotect | format/local_heap.rs |
| 5933130b61 | stack overflow in H5B get_info (recursion bound) | format/btree_v1.rs |
| 8117f4c75f | reject malformed external link data | hl/link.rs (`extern_traverse`) |
| 1da455e53a | superblock address checks vs stored EOF (skip multi/split); H5VM | format/superblock.rs, format/vm.rs |
| cfcd7fe742 | malformed fill value check in H5Pdcpl | messages/fill_value.rs, plist |
| a3892b08aa | memory-safety fixes in stdio VFD / native VOL | engine/vfd.rs, vol_api.rs |

### B2. Chunked dataset I/O (H5Dchunk, pre-threading)
| sha | what |
|---|---|
| d926e3cbd0 | chunk buffer handling fixes (H5Dchunk, H5Z, deflate) |
| e124c36c55 | accept chunk dims encoded with more bytes than necessary (**read-compat**) |
| 01b7084924 | no mem→file fill conversion for vlen reads of nonexistent chunks |
| bc8f3cb38f | missing H5D__chunk_unlock on failure |
| 400de1dc95 | pre-size chunk buffer; nbit/scale-offset no-op return values |
| 761c5e8726 | detect filtered chunk size overflow with small size-of-sizes |
| 2854a25fb9, 4972bf133d | H5Dint const-ref init; vlen use after closing another dataset handle |
| 270a425954 | H5Dchunk part of h5_using_native_vol fix |

Re-check perf after this batch (chunk read path is the hot path).

### B3. Filters
| sha | what |
|---|---|
| a3cf1ea82c | CVEs in nbit / Fletcher32 decode |
| 7e2c2967e7 | scale-offset decode heap over-read |
| cdb13c4de9 | bound filter header reads to stored chunk length (fletcher32, scaleoffset, szip) |
| 9b909de955 | scale-offset write-path integer overflow (writer) |
| 31715cc6d3 | nbit always-true comparison |
| bafc55cfb0 | error printing for internal filters (H5Z.c) |
| 21e852529e | skip set_local/callbacks when can_apply is false (H5D*, H5HF*, H5Z) |
| bc2d879847, 6533bcc0f6 | H5Pmodify_filter past pipeline; filter-count assertion |
| 93b877bb70 | built-in filter structs static + `H5Z__<filter>_register()` (registry.rs shape) |
| 72b352bd7f, 322d9366d8 | deflate build/warning only — likely N/A |

### B4. Virtual datasets
7d3f2397e2 (source selections vs source extent), 6bde345760 (VDS mapping
count overflow, H5Pdcpl) → hl/dataset/virtual_decode.rs, plist/dataset_create.rs.

### B5. Datatype conversion and API semantics
- 9f6e03133e small negative float → signed int conversion (H5Tconv_float) → hl/conversion.rs
- 8a48c7ced8 NULL H5A_operator2_t
- 714c30701c H5I_get_type() result checks across ~20 API files (mechanical, large)
- a32ec38b6f unused-param muffling (N/A unless signature changes)
- ba7c999179, 4b1ffa68a8, fffcabb3ef: public constants / version → 2.4.0; update
  the crate's reported libhdf5 version constants

### B6. File space, page buffer, cache
6fd5deec90 (page buffer metadata reservation & page-count accounting, H5MF/H5PB),
1a319c511a (close FSM on error in H5MF_get_free_sections), 89bb7204fb (page buffer
error checks), a72c646d82 (NDEBUG typo, H5Centry) → engine/page_buffer.rs,
file_space.rs, metadata_cache.rs.

### B7. Error stack
f934da4bfe (leaks/refcounts in H5E), d42a2383dc (no error when driver has no info
block), e4b6a96472 (no abort on infinite loop at library close), plus the H5E parts
of 55e183236f / 643def42d1 → error.rs / engine H5E functions.

### B8. Internal threading (largest; translate final design only)
Series: 1d946c7028 (threaded chunk reads) → 74728d39d3 → ab5df5526c (separate
internal threading from API thread safety) → d3f4586b45 (thread-safe filters,
40 files) → 5bfabd5bba, c0679f6bf5, 78c25cf819, 643def42d1, 55e183236f,
a73e26f9a9, 77c856b333.
Translate the state at the target directly: dxpl/fapl properties
(`H5TSset_internal_threads`, num_threads==1 means no pool), `H5D__chunk_thread_read`,
per-thread error-stack rules, filter thread-safety flag. Map pthread pools to
std::thread (scoped) in engine/threading.rs; no rayon unless it is already a
dependency. **Decision needed** (see below).

### B9. Plugins
86bdc78365 digital signature verification for plugins (H5PLsig.c, +1510).
**Decision needed** (see below). 55e183236f's "non-reentrant plugins may call H5E"
goes with B7/B8.

### B10. VFDs
- ROS3: 1325d30b21 (block cache), 55d179733c, 530da2cef6, f8f0379c7c, 31c25215b1
  (endpoint from AWS config), 869c149fd2. Rust has only the ROS3 fapl/superblock
  driver-info encode, so port only fapl property and sb-info changes; the rest is N/A.
- MPI-IO 9dc6cd2f1f: N/A unless engine/vfd.rs models mpio (only context flags today).

### N/A (build, docs, comments, tools, hl, java, fortran)
53ef614d9e, e4c16e9fca, 4891139ebd, b1227f798e, b6a9b4820e, 975d7d895b,
32022649cc, 9a03597aa6, cda2018347, 70ca31e43d, 0926ec1991, d47772d15e,
02c5cfd8ba, 26c0c87455, d0be928f5a, 328344eac1, d8716a8c7b, plus every commit
that touches no `src/` file (201). Run them through the impact script once to
confirm, then mark N/A in the table.

## Per-batch procedure

1. `scripts/upstream-impact.sh` on every sha in the batch → C fn → Rust fn list.
2. Read the end-state diff for those functions (`git -C hdf5 diff 62701c4 e31c05781f -- <file>`),
   checking against the per-commit diffs to see the purpose of each change.
3. Translate; add new mapping entries to `ccc_mapping.toml`.
4. Port the upstream tests the batch added; add crafted fixtures for the CVE fixes.
5. Verify: `cargo test`, fixture regeneration with the new reference libhdf5,
   `scripts/tracehash-compare.sh` on affected paths, `ccc-rs constants-diff` on
   touched functions, perf benchmark for B2/B3/B8.
6. Commit with an `Upstream:` trailer; update the tracking table.

## Phase 2 — close out

1. Move `hdf5/` to `e31c05781f` (rebased tracehash patch on top); `git describe`
   clean apart from the patch.
2. Sweep: `git log e31c05781f..origin/develop -- src` for anything that landed
   meanwhile; run them through the same procedure (repeat until empty, or pin).
3. Update README: base commit, branch (`develop`, version 2.4.0-dev), benchmark
   baseline note; update `ccc_missing_roadmap.md` (`ccc-rs missing` against new src).
4. Full `ccc-rs missing` diff old vs new C tree to catch functions that upstream
   added without us noticing in a commit.

## Decisions

1. **Target**: develop tip `e31c05781f` (decided 2026-12-21). For reference:
   `2.3.0` branched from develop at `3447b0b751c` (2026-11-04) and is roughly a
   subset of it (its 4 `src/` commits are cherry-picks). Develop adds ~10 small
   `src/` fixes on top.
2. **B8 threading**: port it, using the final design only.
3. **B9 plugin signatures**: port it behind an optional cargo feature
   (pure-Rust crypto, off by default).

## Rough effort

B1 ~15 commits, small each; B2/B3 medium, chunk path needs perf checks;
B8 is the single largest (~2.5k lines of C changes); B5's 714c30701c is large but
mechanical. Suggested order: Phase 0 → B1 → B2 → B3 → B4 → B5 → B6 → B7 → B8 →
B9/B10 → Phase 2.

## Phase 0 results (2026-12-21)

- Baseline `cargo test --workspace`: 1703 passed, 0 failed, 5 ignored.
- Read benchmark (`scripts/run-read-benchmark.sh`, 32M f64, chunk 1M, 5 s):
  deflate-1 avg 167.5 ms / best 147.5 ms; no filter avg 299.4 ms / best 263.0 ms.
  The script's `bench-read` call was fixed to pass the dataset name.
- Local libhdf5 instrumentation saved as
  `tools/patches/libhdf5-tracehash-62701c4.patch` (replaced by the e31c05781f patch in Phase 2; still in git history) and as branch `port-62701c4`
  in `hdf5/` (the tracehash corpus workflow itself is retired, see
  `tracehash_divergence.md`).
- Reference build of the target: `git -C hdf5 worktree add ../hdf5-target e31c05781f`,
  CMake RelWithDebInfo with tests and tools, installed in `hdf5-target/install`
  (h5dump 2.4.0). Gitignored.
- Tooling: `scripts/upstream-impact.py` (changed C function → Rust function),
  `scripts/upstream-sync-table.py` (table generator), `scripts/upstream-sync-mark.py`
  (row status updates, rust-commit fill).

## Gaps found during the sync (predating 62701c4)

- **G1. Layout message version 5.** libhdf5 already wrote layout v5 at the
  base commit (`H5O_LAYOUT_VERSION_LATEST`, used for `H5F_LIBVER_V200`/latest
  bounds), and the Rust decoder rejects it ("data layout message version 5"):
  a chunked dataset written by libhdf5 2.x with `libver=latest` cannot be read.
  v5 is encoded like v4; the difference is the filtered chunk-size field
  width in the fixed-array, extensible-array and v2 B-tree chunk indexes
  (`H5F_SIZEOF_SIZE` instead of the v4 formula `1 + bytes(chunk size)`).
  Not an upstream commit in range, so it is tracked here, not in
  upstream_sync.md. **Resolved 2026-12-21**: the decoder accepts versions
  up to `H5O_LAYOUT_VERSION_LATEST` (5); the index readers already used the
  "size of lengths" width for `version > 4`. Fixture
  `tests/data/hdf5_ref/layout_v5_chunk_indexes.h5` (written by libhdf5 2.4.0)
  covers fixed array, extensible array, v2 B-tree and single chunk.

## Batch results (2026-12-21)

| Batch | Rust commit | Outcome |
|---|---|---|
| B1 metadata hardening | 8c221ab | ported (superblock, layout, continuation, group B-tree level checks) |
| B2 chunk I/O | a54c8ce | ported (chunk encoding width, vlen fill reads) |
| B3 filters | 041f62f | ported (scale-offset, fletcher32, nbit, deflate checks) |
| B4 VDS | a55dd0a | ported; nested VDS sources selecting beyond the source extent now fail, as in libhdf5 2.4.0 (vds_nested_test updated) |
| B5 datatype/API | 4289d37 | float→int fix already present (regression test); rest N/A |
| B6 page buffer/file space | 69f0e97 | N/A |
| B7 error stack | 4133448 | N/A / already present |
| B8 threading | 643e991 | ported: `H5TSset_internal_threads`, `io_threads`, threaded chunk reads (off by default) |
| B9 plugin signatures | 8cfc332 | ported behind `plugin-signatures` (rsa + sha2), off by default |
| B10 VFDs | 7689efd | ROS3 block-caching FAPL ported; driver I/O, MPI N/A |

## Phase 2 results (2026-12-21)

1. `hdf5/` is on branch `port-e31c05781f`: `e31c05781f` plus the tracehash
   instrumentation commit (conflicts in `H5Olayout.c`, `H5Sselect.c`, `H5Z.c`
   resolved by keeping upstream's code and adding the probes). The probe header
   `src/H5tracehash_probe.h`, untracked before, is now part of the commit. The
   patched library builds (no-op probe mode). Saved as
   `tools/patches/libhdf5-tracehash-e31c05781f.patch`; branch `port-62701c4`
   is kept.
2. Sweep: the local `origin/develop` is `e31c05781f` (0 newer commits); the
   target stays pinned there.
3. README: base commit, branch and version, changelog line, threading note
   and the `plugin-signatures` feature. `analysis/ccc_missing_roadmap.md` is an
   untracked working note and was left alone.
4. `ccc-rs missing` against the old and new C trees: 255 → 274 missing after
   mapping the new Rust functions (`ccc_mapping.toml`). The new names are
   ROS3 driver internals (`H5FD__ros3_close/cmp/determine_io_reqs`,
   `H5FD__s3comms_get_aws_endpoint`), libhdf5's API/internal lock machinery
   (`H5TS_internal_lock/unlock`, `H5TS_first_thread_init`,
   `H5E_errors_disabled`), built-in filter registration helpers from
   93b877bb70/d3f4586b45 (`H5Z__*_register`, `H5Z_can_apply`, `H5Z_set_local`,
   `H5Z__find_idx_load`), and names that moved between matches when new C
   functions competed for the same Rust names (e.g. `H5B2__cache_hdr_serialize`,
   whose mapping points at a renamed `cache_hdr_serialize_into`). Parser
   artifacts also show up (`H5Zregister` and `H5Z__prelude_callback` exist in
   both trees). None is an untranslated upstream behaviour change.
5. Read benchmark after the sync, interleaved A/B against the Phase 0 commit
   (73beb91) on the same loaded machine, unfiltered 32M f64, 4 s per run:
   base avg 305/310/314 ms, synced avg 304/304/310 ms (best 278/285/280 vs
   275/273/279). Deflate: 161 ms avg / 144 ms best vs 167.5 / 147.5 at Phase 0.
   No regression.

## Follow-up sync: e31c05781f → 0419178bd24 (2026-12-30)

13 commits, 5 touching `src/`, same procedure (rows appended to
`upstream_sync.md` with `scripts/upstream-sync-table.py --range ... --append`).

| Batch | Upstream | Outcome |
|---|---|---|
| S1 | 6ce44690985 v2 B-tree validation | ported: `merge_percent < split_percent / 2` and the u16 node capacity in the header parameters; root record counts checked against node capacities when the header is read; child total-record range and the sum of child totals against the parent's total in every internal node decode (reader and chunk B-tree editor). Error texts follow libhdf5. |
| S2 | 8d9af973166, 6ec514e9300 H5Drefresh | already present / N/A: Rust datasets keep no access property list and refresh is a no-op |
| S3 | d6fb2308da8 zero chunk dimension | already present (layout decode refuses it); regression test added |
| S4 | 82232f282bd byte cursor | the cursor itself is N/A. Five behaviour changes ported: filtered v2 B-tree chunk record with undefined address or zero size; dense link/attribute name index records shorter than their class; global heap free-space object smaller than its header (was a `break` on size 0); SOHM index list max above 5000; fractal heap direct block smaller than its prefix (unchecksummed read path). Everything else is already refused (Rust bounds a message decode by its declared size; the superblock refuses `sizeof_size > 8`) or has no Rust decoder (on-disk free-space sections, SOHM lists, revised references). |

Read benchmarks (release, best of 15, A/B against the pre-sync commit): a
filtered 2-D dataset with 62,500 chunks in a v2 B-tree index read in 379-411 ms
vs 397-427 ms before, and 200,000 variable-length strings in 58-64 ms vs 58-66
ms: no change beyond noise.
