"""Tamper-evident, hash-chained result ledger for benchmark runs -- the same
idea as the `sasana` project (github.com/sahiee-dev/Sasana): every record's
hash depends on the previous record's hash, so editing or deleting any past
entry breaks every hash after it. Anyone can independently re-verify the
chain with `ResultLedger.verify(path)` without trusting this codebase.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


class ResultLedger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self._prev_hash = GENESIS_HASH
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if not line.strip():
                    continue
                entry = json.loads(line)
                self._seq = entry["seq"] + 1
                self._prev_hash = entry["hash"]

    def append(self, record: dict) -> dict:
        entry = {
            "seq": self._seq,
            "timestamp": time.time(),
            "prev_hash": self._prev_hash,
            "record": record,
        }
        entry_hash = hashlib.sha256(_canonical(entry).encode()).hexdigest()
        entry["hash"] = entry_hash
        with self.path.open("a") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        self._seq += 1
        self._prev_hash = entry_hash
        return entry

    @staticmethod
    def verify(path: str | Path) -> tuple[bool, str]:
        path = Path(path)
        if not path.exists():
            return False, "ledger file does not exist"
        expected_prev = GENESIS_HASH
        count = 0
        for line_no, line in enumerate(path.read_text().splitlines()):
            if not line.strip():
                continue
            entry = json.loads(line)
            stored_hash = entry.pop("hash")
            if entry["prev_hash"] != expected_prev:
                return False, f"line {line_no}: prev_hash mismatch (chain broken)"
            recomputed = hashlib.sha256(_canonical(entry).encode()).hexdigest()
            if recomputed != stored_hash:
                return False, f"line {line_no}: hash mismatch (entry {entry.get('seq')} was altered)"
            expected_prev = stored_hash
            count += 1
        return True, f"verified {count} entries, chain intact"
