"""Generic frozen-config hash auditor for frozen_blind_v2.json.

Finds every `<name>_sha256` / `sha256` entry paired with a sibling
`<name>_checkpoint` / `<name>_implementation` / `checkpoint` / `implementation`
path and verifies the live file's SHA256 (uppercase hex). Fields like
`previous_sha256` (historical records without a live path) are skipped.

Exit code 0 iff every discovered check matches. Covers the takeover-selector
and pipeline fields added in D/E phases, which the 2026-08-19 handover ps1
does not know about.

Usage (from repo root):
  python stage2_iccd/scripts/verify_frozen_hashes.py
  python stage2_iccd/scripts/verify_frozen_hashes.py --config stage2_iccd/configs/frozen_blind_v2.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def iter_checks(node, path=()):
    if isinstance(node, dict):
        for key, value in node.items():
            if "previous" in key:
                continue  # historical records, not verifiable against live files
            if (key == "sha256" or key.endswith("_sha256")) and isinstance(value, str):
                prefix = key[: -len("_sha256")] if key.endswith("_sha256") else ""
                for cand in (
                    f"{prefix}_checkpoint",
                    f"{prefix}_implementation",
                    "implementation",
                    "checkpoint",
                ):
                    if isinstance(node.get(cand), str):
                        yield ".".join(path + (key,)), node[cand], value
                        break
            elif isinstance(value, (dict, list)):
                yield from iter_checks(value, path + (key,))
    elif isinstance(node, list):
        for idx, value in enumerate(node):
            yield from iter_checks(value, path + (f"[{idx}]",))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="stage2_iccd/configs/frozen_blind_v2.json")
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args()

    repo = Path(args.repo_root)
    cfg = json.loads((repo / args.config).read_text(encoding="utf-8"))
    checks = list(iter_checks(cfg))
    if not checks:
        print("No hash checks discovered; config schema may have changed.")
        return 1
    ok_all = True
    for name, rel_path, expected in checks:
        file_path = repo / rel_path
        if not file_path.exists():
            print(f"{name}: MISSING FILE ({rel_path})")
            ok_all = False
            continue
        actual = hashlib.sha256(file_path.read_bytes()).hexdigest().upper()
        match = actual == expected
        ok_all &= match
        print(f"{name}: {'OK' if match else 'MISMATCH'} ({rel_path})")
        if not match:
            print(f"  expected {expected}\n  actual   {actual}")
    print(f"{sum(1 for _ in checks)} checks, ALL OK" if ok_all else "FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
