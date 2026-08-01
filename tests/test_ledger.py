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
