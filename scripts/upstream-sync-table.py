#!/usr/bin/env python3
"""Generate analysis/upstream_sync.md: one row per upstream commit in BASE..TARGET.

usage: scripts/upstream-sync-table.py [--range BASE..TARGET] [--append | --print]

Without --range, regenerates the first sync (62701c4..e31c05781f) and
overwrites the file. With --append, the rows of the given range are appended
to the file as a new section, for each later sync. After that, set the
status/note columns with upstream-sync-mark.py.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "hdf5")
BASE, TARGET = "62701c4c7977", "e31c05781f"
for _i, _arg in enumerate(sys.argv):
    if _arg == "--range":
        BASE, TARGET = sys.argv[_i + 1].split("..")

B = {
    "B1": "3fa6ed6e9d a3892b08aa 20f0b9564b 6f70e3d276 abbb48b9cb 1da455e53a b7b85e7abf 10f1af5528 "
          "91fc37c332 cfcd7fe742 8117f4c75f 5933130b61 07129ce4eb a927a4210d e170b318a1 32ef22e1d2 76cccacb2d",
    "B2": "d926e3cbd0 e124c36c55 01b7084924 bc8f3cb38f 400de1dc95 2854a25fb9 761c5e8726 4972bf133d 270a425954",
    "B3": "72b352bd7f 322d9366d8 bafc55cfb0 a3cf1ea82c 7e2c2967e7 cdb13c4de9 9b909de955 93b877bb70 "
          "bc2d879847 21e852529e 6533bcc0f6 31715cc6d3",
    "B4": "7d3f2397e2 6bde345760",
    "B5": "a32ec38b6f 8a48c7ced8 4b1ffa68a8 ba7c999179 714c30701c fffcabb3ef 9f6e03133e",
    "B6": "6fd5deec90 89bb7204fb a72c646d82 1a319c511a",
    "B7": "e4b6a96472 f934da4bfe d42a2383dc",
    "B8": "1d946c7028 74728d39d3 ab5df5526c d3f4586b45 5bfabd5bba c0679f6bf5 78c25cf819 55e183236f "
          "643def42d1 a73e26f9a9 77c856b333",
    "B9": "86bdc78365",
    "B10": "55d179733c 1325d30b21 9dc6cd2f1f f8f0379c7c 530da2cef6 31c25215b1 869c149fd2",
    # Sync e31c05781f..0419178bd24
    "S1": "6ce4469098",
    "S2": "8d9af97316 6ec514e930",
    "S3": "d6fb2308da",
    "S4": "82232f282b",
}
NA_SRC = {
    "53ef614d9e": "build config header", "e4c16e9fca": "Fortran/build config", "4891139ebd": "public header docs",
    "b1227f798e": "doc comment", "b6a9b4820e": "public header docs", "32022649cc": "build settings",
    "328344eac1": "comment", "9a03597aa6": "build settings", "cda2018347": "hl/H5DS + build settings",
    "975d7d895b": "public header docs", "70ca31e43d": "CMake", "0926ec1991": "build settings",
    "d47772d15e": "CMake/pkg-config", "02c5cfd8ba": "CMake compiler wrappers", "26c0c87455": "CMake",
    "d0be928f5a": "comments in H5SL.c", "d8716a8c7b": "Cygwin export macros",
    "0419178bd2": "comment typo in H5Tconv_macros.h",
}


def git(*args):
    return subprocess.run(["git", "-C", REPO, *args], check=True, capture_output=True, text=True).stdout


def main():
    batch_of = {s: b for b, shas in B.items() for s in shas.split()}
    rows = []
    log = git("log", "--reverse", "--format=%h%x09%ad%x09%s", "--date=short", "--abbrev=10", f"{BASE}..{TARGET}")
    seen = set()
    for line in log.splitlines():
        sha, date, title = line.split("\t", 2)
        sha = sha[:10]
        seen.add(sha)
        files = [f for f in git("show", "--format=", "--name-only", sha).splitlines() if f]
        tops = sorted({f.split("/")[0] for f in files})
        if sha in batch_of:
            batch, status, note = batch_of[sha], "todo", ""
        elif sha in NA_SRC:
            batch, status, note = "-", "N/A", NA_SRC[sha]
        elif any(f.startswith("src/") for f in files):
            batch, status, note = "?", "todo", "UNASSIGNED src commit"
        else:
            batch, status, note = "-", "N/A", "no src/: " + ", ".join(tops)
        title = title.replace("|", "\\|")
        rows.append(f"| {sha} | {date} | {title} | {batch} | {status} | {note} | |")
    if "--append" in sys.argv:
        section = [
            "",
            f"## Range {BASE} → {TARGET}",
            "",
            "| upstream | date | title | batch | status | note | rust commit |",
            "|---|---|---|---|---|---|---|",
            *rows,
            "",
        ]
        with open(os.path.join(ROOT, "analysis", "upstream_sync.md"), "a") as f:
            f.write("\n".join(section))
        print(f"{len(rows)} rows appended")
        return
    missing = set(batch_of) - seen
    if missing:
        sys.exit(f"batch shas not in range: {sorted(missing)}")
    out = [
        "# Upstream sync tracking: 62701c4 → e31c05781f",
        "",
        "Plan: [upstream_sync_plan.md](upstream_sync_plan.md). Status: `todo` / `ported` /",
        "`merged-into <sha>` / `N/A`. The Rust commit column names the hdf5-pure-rust commit",
        "whose `Upstream:` line lists the sha.",
        "",
        "| upstream | date | title | batch | status | note | rust commit |",
        "|---|---|---|---|---|---|---|",
        *rows,
        "",
    ]
    text = "\n".join(out)
    if "--print" in sys.argv:
        print(text)
    else:
        with open(os.path.join(ROOT, "analysis", "upstream_sync.md"), "w") as f:
            f.write(text)
        print(f"{len(rows)} rows")


if __name__ == "__main__":
    main()
