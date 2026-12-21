#!/usr/bin/env python3
"""Map the C functions an upstream libhdf5 commit changes to their Rust counterparts.

usage: scripts/upstream-impact.py [--repo hdf5] [--all] <sha> [<sha> ...]

For every hunk under src/ in each commit, find the enclosing C function
(libhdf5 style: return type on one line, `NAME(` at column 0 on the next) and
resolve it to Rust via ccc_mapping.toml (`other` -> `rust`/`rust_path`), falling
back to a `fn NAME` search in src/. Prints one line per changed function:

    <sha> <C file>:<C function>  ->  <rust file>:<rust fn> | (no Rust counterpart)

Hunks outside any function (macros, struct defs, headers) are reported as
`<C file>:<top-level>`. With --all, non-src files are listed too.
"""
import argparse
import os
import re
import subprocess
import sys
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FUNC_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(")
NOT_FUNC = {"if", "for", "while", "switch", "return", "sizeof", "defined", "H5_GCC_DIAG_OFF",
            "H5_GCC_DIAG_ON", "H5_GCC_CLANG_DIAG_OFF", "H5_GCC_CLANG_DIAG_ON", "FUNC_ENTER_NOAPI"}


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True,
                          text=True, errors="replace").stdout


def enclosing_functions(lines, ranges):
    """Return the set of function names enclosing any of the 1-based line ranges."""
    starts = []  # (line_no, name)
    for i, line in enumerate(lines, 1):
        m = FUNC_RE.match(line)
        if m and m.group(1) not in NOT_FUNC and not line.rstrip().endswith(";"):
            starts.append((i, m.group(1)))
    found = set()
    for lo, hi in ranges:
        name = None
        for ln, n in starts:
            if ln <= hi:
                name = n
            else:
                break
        # a hunk before the first function, or in a header, is top-level
        found.add(name or "<top-level>")
    return found


def hunk_ranges(diff_text):
    old, new = [], []
    for m in re.finditer(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", diff_text, re.M):
        os_, oc, ns, nc = int(m.group(1)), int(m.group(2) or 1), int(m.group(3)), int(m.group(4) or 1)
        if nc:
            new.append((ns, ns + nc - 1))
        if oc:
            old.append((os_, os_ + oc - 1))
    return old, new


def load_mapping():
    with open(os.path.join(ROOT, "ccc_mapping.toml"), "rb") as f:
        data = tomllib.load(f)
    m = {}
    for e in data.get("entries", []):
        m.setdefault(e["other"], []).append((e.get("rust_path", "?"), e["rust"]))
    return m


def grep_rust(name):
    r = subprocess.run(["grep", "-rnE", rf"fn {re.escape(name)}\b", os.path.join(ROOT, "src")],
                       capture_output=True, text=True)
    out = []
    for line in r.stdout.splitlines():
        path, ln, _ = line.split(":", 2)
        out.append((os.path.relpath(path, os.path.join(ROOT, "src")) + ":" + ln, name))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.join(ROOT, "hdf5"))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("shas", nargs="+")
    a = ap.parse_args()
    mapping = load_mapping()
    for sha in a.shas:
        short = git(a.repo, "rev-parse", "--short=10", sha).strip()
        title = git(a.repo, "log", "-1", "--format=%s", sha).strip()
        print(f"## {short} {title}")
        files = [f for f in git(a.repo, "show", "--format=", "--name-only", sha).split("\n") if f]
        for path in files:
            if not path.startswith("src/") or not path.endswith((".c", ".h")):
                if a.all:
                    print(f"{short} {path}  (non-src)")
                continue
            diff = git(a.repo, "show", "--format=", "-U0", sha, "--", path)
            old_r, new_r = hunk_ranges(diff)
            funcs = set()
            for rev, ranges in ((f"{sha}", new_r), (f"{sha}^", old_r)):
                if not ranges:
                    continue
                try:
                    text = git(a.repo, "show", f"{rev}:{path}")
                except subprocess.CalledProcessError:
                    continue
                funcs |= enclosing_functions(text.split("\n"), ranges)
            cfile = path[len("src/"):]
            for fn in sorted(funcs):
                if fn == "<top-level>" or cfile.endswith(".h"):
                    print(f"{short} {cfile}:{fn}  ->  (declarations/macros; check by hand)")
                    continue
                hits = mapping.get(fn) or grep_rust(fn)
                if hits:
                    tgt = ", ".join(f"{p}:{r}" for p, r in hits)
                    print(f"{short} {cfile}:{fn}  ->  {tgt}")
                else:
                    print(f"{short} {cfile}:{fn}  ->  (no Rust counterpart)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
