import json

from loom.bench.ledger import ResultLedger


def test_append_and_verify(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = ResultLedger(path)
    ledger.append({"event": "a", "value": 1})
    ledger.append({"event": "b", "value": 2})

    ok, msg = ResultLedger.verify(path)
    assert ok, msg


def test_tampering_is_detected(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = ResultLedger(path)
    ledger.append({"event": "a", "value": 1})
    ledger.append({"event": "b", "value": 2})
    ledger.append({"event": "c", "value": 3})

    lines = path.read_text().splitlines()
    entry = json.loads(lines[1])
    entry["record"]["value"] = 999  # tamper with a past entry
    lines[1] = json.dumps(entry)
    path.write_text("\n".join(lines) + "\n")

    ok, msg = ResultLedger.verify(path)
    assert not ok
    assert "entry 1" in msg or "mismatch" in msg


def test_reopening_ledger_continues_chain(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ResultLedger(path).append({"event": "a"})
    ResultLedger(path).append({"event": "b"})  # fresh instance, must read prior tail

    ok, msg = ResultLedger.verify(path)
    assert ok, msg
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["seq"] == 1


def test_verify_missing_file_reports_clearly():
    ok, msg = ResultLedger.verify("/nonexistent/path/ledger.jsonl")
    assert not ok
    assert "does not exist" in msg


def test_verify_tolerates_blank_lines(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = ResultLedger(path)
    ledger.append({"event": "a"})
    ledger.append({"event": "b"})

    with path.open("a") as f:
        f.write("\n\n")  # trailing blank lines shouldn't break verification

    ok, msg = ResultLedger.verify(path)
    assert ok, msg


def test_deleted_line_breaks_the_chain(tmp_path):
    """Deleting a past entry outright (not just editing its content) must
    also be caught -- this exercises the prev_hash-mismatch branch, distinct
    from the hash-mismatch branch that content tampering hits."""
    path = tmp_path / "ledger.jsonl"
    ledger = ResultLedger(path)
    ledger.append({"event": "a"})
    ledger.append({"event": "b"})
    ledger.append({"event": "c"})

    lines = path.read_text().splitlines()
    del lines[1]  # remove the middle entry entirely
    path.write_text("\n".join(lines) + "\n")

    ok, msg = ResultLedger.verify(path)
    assert not ok
    assert "prev_hash mismatch" in msg
