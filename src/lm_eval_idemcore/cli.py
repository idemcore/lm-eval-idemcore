# SPDX-License-Identifier: Apache-2.0
"""`lm-eval-idemcore run ...` and `lm-eval-idemcore verify RECEIPTS.jsonl`.

`run` imports the Idemcore backend (registering `--model idemcore`) and then hands over to lm-eval's own CLI with the
remaining arguments unchanged. It works with every lm-eval release, including those that cannot yet discover
backends through entry points. `verify` checks a receipt log offline (see `receipts.py`).
"""
from __future__ import annotations

import sys
from typing import Optional, Sequence

from . import receipts

USAGE = """usage: lm-eval-idemcore run [lm-eval run arguments ...]     run lm-eval with `--model idemcore` available
       lm-eval-idemcore verify RECEIPTS.jsonl [--keys-file F] [--fetch-log] [--json]
"""


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "run":
        from . import model  # noqa: F401  (registers the `idemcore` backend)
        from lm_eval.__main__ import cli_evaluate

        sys.argv = ["lm-eval", "run", *args[1:]]
        try:
            rc = cli_evaluate()
        except SystemExit as e:  # lm-eval may exit itself
            return int(e.code or 0) if isinstance(e.code, int) or e.code is None else 1
        return int(rc or 0)
    if args and args[0] == "verify":
        return receipts.main(args[1:], prog="lm-eval-idemcore verify")
    if not args or args[0] in ("-h", "--help"):
        print(USAGE)
        return 0 if args else 2
    # 0.1.0 compatibility: `lm-eval-idemcore RECEIPTS.jsonl ...` meant verify
    return receipts.main(args, prog="lm-eval-idemcore")


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
