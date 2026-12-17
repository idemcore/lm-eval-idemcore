"""End to end through lm_eval.simple_evaluate with a local task and the fake API (no network)."""
import json

import lm_eval
import pytest
from lm_eval.tasks import TaskManager

from fake_idemcore import default_answer
from lm_eval_idemcore.receipts import main as verify_main, read_records, verify_file

QUESTIONS = [f"question number {i}" for i in range(5)]


@pytest.fixture
def task_dir(tmp_path):
    data = tmp_path / "data.jsonl"
    data.write_text("\n".join(json.dumps(
        {"question": q, "answer": default_answer([{"role": "user", "content": q}])}) for q in QUESTIONS))
    d = tmp_path / "tasks"
    d.mkdir()
    (d / "idem_tiny_qa.yaml").write_text(f"""task: idem_tiny_qa
dataset_path: json
dataset_kwargs:
  data_files:
    test: {data}
output_type: generate_until
test_split: test
doc_to_text: "{{{{question}}}}"
doc_to_target: "{{{{answer}}}}"
generation_kwargs:
  until: ["\\n"]
  do_sample: false
  temperature: 0
  max_gen_toks: 32
metric_list:
  - metric: exact_match
    aggregation: mean
    higher_is_better: true
metadata:
  version: 1.0
""")
    return str(d)


def _run(fake, task_dir, log, **kw):
    text = ",include_text=true" if kw.pop("include_text", False) else ""
    return lm_eval.simple_evaluate(
        model="idemcore", model_args=f"model=test-model,base_url={fake.base_url},receipt_log={log}{text}",
        tasks=["idem_tiny_qa"], task_manager=TaskManager(include_path=task_dir), log_samples=True,
        bootstrap_iters=0, **kw)


def test_simple_evaluate_scores_and_logs_receipts(fake, task_dir, tmp_path, keys):
    log = tmp_path / "receipts.jsonl"
    res = _run(fake, task_dir, log)
    assert res["results"]["idem_tiny_qa"]["exact_match,none"] == 1.0
    recs = read_records(log)
    assert len(recs) == 5
    assert sorted(r["context"]["doc_id"] for r in recs) == [0, 1, 2, 3, 4]
    assert {r["context"]["task"] for r in recs} == {"idem_tiny_qa"}
    s = verify_file(log, keys=keys)
    assert (s.total, s.ok, s.failed) == (5, 5, 0)


def test_two_runs_give_identical_outputs_against_a_deterministic_backend(fake, task_dir, tmp_path):
    # This checks the harness plumbing only (same requests -> same recorded outputs with a deterministic stand-in);
    # it makes no claim about the real service.
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _run(fake, task_dir, a, include_text=True)
    _run(fake, task_dir, b, include_text=True)
    texts = lambda p: [r["disclosure"]["output_text"] for r in sorted(read_records(p), key=lambda r: r["context"]["doc_id"])]
    assert texts(a) == texts(b)


def test_with_chat_template(fake, task_dir, tmp_path, keys):
    log = tmp_path / "chat.jsonl"
    res = _run(fake, task_dir, log, apply_chat_template=True)
    assert res["results"]["idem_tiny_qa"]["exact_match,none"] == 1.0
    assert fake.requests[-1]["body"]["messages"][-1]["role"] == "user"
    assert verify_file(log, keys=keys).all_ok


def test_loglikelihood_task_fails_with_clear_error(fake, tmp_path):
    from lm_eval.api.model import LM  # noqa: F401
    from lm_eval_idemcore.model import IdemcoreLM

    lm = IdemcoreLM(model="test-model", base_url=fake.base_url)
    with pytest.raises(NotImplementedError, match="generate_until"):
        lm.loglikelihood([])


def test_verify_cli(fake, task_dir, tmp_path, keys, capsys):
    log = tmp_path / "receipts.jsonl"
    _run(fake, task_dir, log)
    keyfile = tmp_path / "keys.json"
    keyfile.write_text(json.dumps({"keys": keys}))
    assert verify_main([str(log), "--keys-file", str(keyfile)]) == 0
    assert "5/5 receipts verified" in capsys.readouterr().out
    assert verify_main([str(log)]) == 1   # the bundled production keys do not trust the test key
