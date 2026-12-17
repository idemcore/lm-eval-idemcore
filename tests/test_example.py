import os
from pathlib import Path

from lm_eval.tasks import TaskManager

from fake_idemcore import default_answer
import lm_eval

EXAMPLES = Path(__file__).parent.parent / "examples" / "tasks"


def test_example_task_loads_and_runs_against_fake(fake, tmp_path, keys, monkeypatch):
    monkeypatch.chdir(EXAMPLES)   # the example task refers to smoke_qa.jsonl relative to its folder
    fake.answer = lambda messages: "Paris"   # a stand-in model: the example only needs to run end to end here
    log = tmp_path / "r.jsonl"
    res = lm_eval.simple_evaluate(
        model="idemcore", model_args=f"model=test-model,base_url={fake.base_url},receipt_log={log}",
        tasks=["idemcore_smoke_qa"], task_manager=TaskManager(include_path=str(EXAMPLES)), bootstrap_iters=0)
    assert res["results"]["idemcore_smoke_qa"]["exact_match,none"] == 0.2   # only the "Paris" question matches
    from lm_eval_idemcore.receipts import verify_file
    assert verify_file(log, keys=keys).total == 5
