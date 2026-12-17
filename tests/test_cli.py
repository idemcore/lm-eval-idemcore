import subprocess
import sys

import pytest

from fake_idemcore import default_answer
from lm_eval_idemcore.cli import main as cli_main
from lm_eval_idemcore.receipts import verify_file
from test_simple_evaluate import task_dir  # noqa: F401  (fixture)


def test_run_subcommand_registers_backend_and_runs(fake, task_dir, tmp_path, keys, monkeypatch):
    log = tmp_path / "r.jsonl"
    rc = cli_main(["run", "--model", "idemcore", "--model_args",
                   f"model=test-model,base_url={fake.base_url},receipt_log={log}",
                   "--include_path", task_dir, "--tasks", "idem_tiny_qa"])
    assert rc == 0
    s = verify_file(log, keys=keys)
    assert (s.total, s.ok) == (5, 5)


def test_usage_and_legacy_verify_form(capsys, tmp_path):
    assert cli_main([]) == 2
    assert "lm-eval-idemcore run" in capsys.readouterr().out
    assert cli_main(["--help"]) == 0


def test_entry_point_discovery_without_importing_the_backend():
    """Only meaningful on lm_eval versions that load plugins from entry points (newer than 0.4.13)."""
    import lm_eval.api.registry as reg

    if not hasattr(reg, "load_plugins"):
        pytest.skip("this lm_eval release has no entry-point plugin loading; use `lm-eval-idemcore run`")
    code = "from lm_eval.api.registry import get_model; print(get_model('idemcore').__name__)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "IdemcoreLM", out.stderr[-500:]
