#!/usr/bin/env python3
"""Update rows of analysis/upstream_sync.md from 'sha|status|note' lines on stdin.

status: ported / N/A / merged-into <sha> / todo. The rust-commit column is
filled by --fill-commits, which scans `git log` for `Upstream:` lines.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE = os.path.join(ROOT, "analysis", "upstream_sync.md")


def main():
    lines = open(TABLE).read().split("\n")
    idx = {}
    for i, line in enumerate(lines):
        m = re.match(r"^\| ([0-9a-f]{10}) \|", line)
        if m:
            idx[m.group(1)] = i
    if "--fill-commits" in sys.argv:
        log = subprocess.run(["git", "-C", ROOT, "log", "--format=%h%x00%B%x01"],
                             capture_output=True, text=True, check=True).stdout
        for entry in log.split("\x01"):
            if "\x00" not in entry:
                continue
            h, body = entry.strip().split("\x00", 1)
            for m in re.finditer(r"^Upstream:(.*)$", body, re.M):
                for sha in m.group(1).split():
                    sha = sha[:10]
                    if sha in idx:
                        cols = lines[idx[sha]].split(" | ")
                        cols[-1] = f"{h} |"
                        lines[idx[sha]] = " | ".join(cols)
    else:
        for raw in sys.stdin:
            raw = raw.strip()
            if not raw:
                continue
            sha, status, note = raw.split("|", 2)
            sha = sha[:10]
            if sha not in idx:
                sys.exit(f"unknown sha {sha}")
            cols = lines[idx[sha]].split(" | ")
            # | sha | date | title | batch | status | note | rust |
            cols[4] = status
            cols[5] = note.replace("|", "\\|")
            lines[idx[sha]] = " | ".join(cols)
    open(TABLE, "w").write("\n".join(lines))


if __name__ == "__main__":
    main()
