# SPDX-License-Identifier: Apache-2.0
"""Receipt log and offline verification for evaluation runs.

The log is a JSON Lines file written by this package (format name
`idemcore-eval-receipts/v1`; it is this package's own container, not an Idemcore
API format). Each line wraps one signed receipt exactly as the Idemcore API
returned it (`idemcore.receipt` in the response body), plus the evaluation
context it belongs to and, optionally, the values needed to check the prompt and
answer against the receipt's commitments.

Verification is done with the public `idemcore` SDK (`idemcore.verify_receipt`),
so nothing here re-implements signature or hash rules.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

import idemcore

SCHEMA = "idemcore-eval-receipts/v1"

__all__ = [
    "SCHEMA", "ReceiptLog", "VerifyOutcome", "VerifySummary", "record_from_result", "read_records",
    "verify_record", "verify_file", "load_keys_file", "main",
]


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def record_from_result(result: "idemcore.ChatResult", *, context: Optional[Mapping[str, Any]] = None,
                       include_text: bool = False) -> Dict[str, Any]:
    """Build one log record from an SDK `ChatResult`.

    By default the record is hash-only: it holds the signed receipt (which contains only salted
    hashes of the prompt and answer) and the evaluation context, and **no prompt or answer text**.
    With `include_text=True` the prompt messages, salt, output token ids and answer text are stored
    too, which lets anyone re-check the prompt/answer commitments offline. Only opt in when the
    receipt log may contain that text.
    """
    rec: Dict[str, Any] = {
        "schema": SCHEMA,
        "logged_at": _utc_now(),
        "context": dict(context or {}),
        "receipt_id": result.receipt_id,
        "receipt": result.receipt,
        "model": result.model,
        "response_id": result.id,
        "finish_reason": result.finish_reason,
        "usage": dict(result.usage or {}),
        "privacy": result.privacy,
    }
    if include_text:
        rec["disclosure"] = {
            "messages": list(result.messages),
            "salt": result.salt,
            "output_token_ids": result.output_token_ids,
            "output_text": result.text,
        }
    return rec


class ReceiptLog:
    """Thread-safe, append-only JSONL writer (one flushed line per receipt)."""

    def __init__(self, path: "str | os.PathLike[str]"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.count = 0

    def append(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, sort_keys=True)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            self.count += 1


def read_records(path: "str | os.PathLike[str]") -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError as e:
                raise ValueError(f"{path}:{n}: not valid JSON ({e})") from None
            out.append(rec)
    return out


@dataclass
class VerifyOutcome:
    receipt_id: str
    ok: bool
    levels: Dict[str, bool] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VerifySummary:
    total: int
    ok: int
    failed: int
    outcomes: List[VerifyOutcome]

    @property
    def all_ok(self) -> bool:
        return self.total > 0 and self.failed == 0


def load_keys_file(path: "str | os.PathLike[str]") -> Any:
    """Read trusted public keys (a JWK, a list of JWKs, or a JWKS `{"keys": [...]}`)."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def verify_record(record: Mapping[str, Any], *, keys: Any = None, log_text: Optional[str] = None) -> VerifyOutcome:
    """Check one record offline.

    Always runs L1 (receipt format and Ed25519 signature against `keys`, default: the keys
    bundled with the SDK). Runs the disclosure check when the record carries a disclosure,
    and L2 (hash-chain check against the public token log) when `log_text` is given.
    """
    receipt = record.get("receipt")
    rid = str(record.get("receipt_id") or (receipt or {}).get("receipt_id") or "")
    ctx = dict(record.get("context") or {})
    if not isinstance(receipt, Mapping):
        return VerifyOutcome(rid, False, {}, ["record has no receipt object"], ctx)
    errors: List[str] = []
    if record.get("receipt_id") and record["receipt_id"] != receipt.get("receipt_id"):
        errors.append("receipt_id does not match the receipt object")
    d = record.get("disclosure") or {}
    kw: Dict[str, Any] = {}
    if d:
        kw["messages"] = d.get("messages")
        kw["salt"] = d.get("salt")
        kw["output_token_ids"] = d.get("output_token_ids")
        # the displayed text can only be bound when the receipt commits to it
        kw["output_text"] = d.get("output_text") if "output_text_hash" in receipt else None
        if all(v is None for k, v in kw.items() if k != "salt"):
            kw = {}
    try:
        res = idemcore.verify_receipt(receipt, keys=keys, log_text=log_text, **kw)
    except Exception as e:  # malformed input must be reported, not crash a whole file check
        errors.append(f"verifier error: {type(e).__name__}: {e}")
        return VerifyOutcome(rid, False, {}, errors, ctx)
    levels = {name: lv.ok for name, lv in res.levels.items()}
    for name, lv in res.levels.items():
        errors.extend(f"{name}: {e}" for e in lv.errors)
    return VerifyOutcome(rid, res.ok and not errors, levels, errors, ctx)


def verify_file(path: "str | os.PathLike[str]", *, keys: Any = None, client: Optional["idemcore.Idemcore"] = None) -> VerifySummary:
    """Verify every record in a receipt log. With `client`, each receipt's public token log is
    downloaded (`GET /v1/receipts/{id}/log`, needs an API key with the `receipts:read` scope) and L2 runs too."""
    outcomes: List[VerifyOutcome] = []
    for rec in read_records(path):
        log_text = None
        if client is not None and isinstance(rec.get("receipt"), Mapping):
            try:
                log_text = client.get_receipt_log(rec["receipt"]["receipt_id"]).log_text
            except idemcore.IdemcoreError as e:
                outcomes.append(VerifyOutcome(str(rec.get("receipt_id", "")), False, {}, [f"could not fetch log: {e.message}"],
                                              dict(rec.get("context") or {})))
                continue
        outcomes.append(verify_record(rec, keys=keys, log_text=log_text))
    ok = sum(1 for o in outcomes if o.ok)
    return VerifySummary(len(outcomes), ok, len(outcomes) - ok, outcomes)


def main(argv: Optional[Sequence[str]] = None, *, prog: str = "lm-eval_idemcore") -> int:
    p = argparse.ArgumentParser(prog=prog, description="Verify an Idemcore evaluation receipt log offline.")
    p.add_argument("log", help="receipt log (JSON Lines) written by this package")
    p.add_argument("--keys-file", help="trusted public keys (JWK / JWKS JSON). Default: keys bundled with the idemcore SDK")
    p.add_argument("--fetch-log", action="store_true",
                   help="also download each receipt's public token log and run the L2 chain check "
                        "(needs IDEMCORE_API_KEY with receipts:read; optional IDEMCORE_BASE_URL)")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    a = p.parse_args(list(argv) if argv is not None else None)
    keys = load_keys_file(a.keys_file) if a.keys_file else None
    client = idemcore.Idemcore() if a.fetch_log else None
    s = verify_file(a.log, keys=keys, client=client)
    if a.json:
        print(json.dumps({"total": s.total, "ok": s.ok, "failed": s.failed,
                          "failures": [{"receipt_id": o.receipt_id, "errors": o.errors, "context": o.context}
                                       for o in s.outcomes if not o.ok]}, indent=2))
    else:
        print(f"{s.ok}/{s.total} receipts verified")
        for o in s.outcomes:
            if not o.ok:
                print(f"FAIL {o.receipt_id}: {'; '.join(o.errors) or 'not verified'}")
    return 0 if s.all_ok else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
