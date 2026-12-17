import json

import idemcore
import pytest
from lm_eval.api.instance import Instance
from lm_eval.api.registry import get_model

from fake_idemcore import FakeIdemcore, default_answer
from lm_eval_idemcore.model import IdemcoreChatStr, IdemcoreLM
from lm_eval_idemcore.receipts import read_records, verify_file


def make_lm(fake, **kw):
    kw.setdefault("model", "test-model")
    return IdemcoreLM(base_url=fake.base_url, **kw)


def inst(context, gen_kwargs=None, doc_id=0, task="t", idx=0):
    return Instance(request_type="generate_until", doc={}, arguments=(context, gen_kwargs or {}), idx=idx,
                    metadata=(task, doc_id, 1))


def test_registered_through_entry_point():
    assert get_model("idemcore") is IdemcoreLM


def test_create_from_arg_string_accepts_what_lm_eval_passes(fake):
    lm = IdemcoreLM.create_from_arg_string(f"model=test-model,base_url={fake.base_url},num_concurrent=2",
                                           {"batch_size": 1, "max_batch_size": None, "device": None})
    assert lm.model == "test-model" and lm.num_concurrent == 2


def test_request_contract(fake):
    lm = make_lm(fake, max_gen_toks=32)
    out = lm.generate_until([inst("What is 2+2?")])
    assert out == [default_answer([{"role": "user", "content": "What is 2+2?"}])]
    req = fake.requests[-1]
    assert req["path"] == "/v1/chat/completions"
    assert req["headers"]["Authorization"] == "Bearer ick_test_key"
    body = req["body"]
    assert body["model"] == "test-model" and body["max_tokens"] == 32
    assert body["messages"] == [{"role": "user", "content": "What is 2+2?"}]
    assert body["idemcore"] == {"privacy": "hash_only"}
    for field in ("temperature", "top_p", "seed", "stop", "n", "logprobs"):
        assert field not in body, field


def test_gen_kwargs_policy(fake, caplog):
    lm = make_lm(fake)
    lm.generate_until([inst("a", {"temperature": 0, "do_sample": False, "max_gen_toks": 10, "top_p": 0.9, "seed": 3})])
    body = fake.requests[-1]["body"]
    assert body["max_tokens"] == 10 and "top_p" not in body and "seed" not in body
    with pytest.raises(ValueError, match="greedily"):
        lm.generate_until([inst("a", {"temperature": 0.7})])
    with pytest.raises(ValueError, match="greedily"):
        lm.generate_until([inst("a", {"do_sample": True})])
    lm.generate_until([inst("a", {"max_gen_toks": 99999})])
    assert fake.requests[-1]["body"]["max_tokens"] == 2048


def test_until_truncates_client_side_and_receipt_covers_full_answer(fake, tmp_path, keys):
    fake.answer = lambda m: "42\nExplanation: because"
    log = tmp_path / "r.jsonl"
    lm = make_lm(fake, receipt_log=str(log), include_text="true")
    assert lm.generate_until([inst("q", {"until": ["\n"]})]) == ["42"]
    assert lm.generate_until([inst("q", {"until": ["zzz", "Expl"]})]) == ["42\n"]
    assert lm.generate_until([inst("q", {})]) == ["42\nExplanation: because"]
    recs = read_records(log)
    assert [r["harness"]["truncated_at_until"] for r in recs] == [True, True, False]
    assert recs[0]["disclosure"]["output_text"] == "42\nExplanation: because"   # the receipt binds the full text
    s = verify_file(log, keys=keys)
    assert (s.total, s.ok) == (3, 3)


def test_chat_template_round_trip(fake):
    lm = make_lm(fake)
    history = [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "q1"},
               {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}]
    ctx = lm.apply_chat_template(history)
    assert isinstance(ctx, IdemcoreChatStr)
    lm.generate_until([inst(ctx)])
    assert fake.requests[-1]["body"]["messages"] == history
    with pytest.raises(NotImplementedError):
        lm.apply_chat_template(history, add_generation_prompt=False)
    assert lm.tokenizer_name == "idemcore-chat/test-model"


def test_loglikelihood_is_refused_with_a_clear_message(fake):
    lm = make_lm(fake)
    with pytest.raises(NotImplementedError, match="log-probabilities"):
        lm.loglikelihood([])
    with pytest.raises(NotImplementedError, match="log-probabilities"):
        lm.loglikelihood_rolling([])


def test_receipt_log_carries_task_doc_and_repeat(fake, tmp_path, keys):
    log = tmp_path / "r.jsonl"
    lm = make_lm(fake, receipt_log=str(log))
    lm.generate_until([inst("a", doc_id=7, task="taskA", idx=0), inst("b", doc_id=8, task="taskB", idx=1)])
    recs = read_records(log)
    assert [(r["context"]["task"], r["context"]["doc_id"], r["context"]["repeat_idx"]) for r in recs] == [
        ("taskA", 7, 0), ("taskB", 8, 1)]
    assert verify_file(log, keys=keys).all_ok


def test_receipt_log_is_hash_only_by_default(fake, tmp_path, keys):
    fake.answer = lambda m: "SECRET-ANSWER"
    log = tmp_path / "r.jsonl"
    make_lm(fake, receipt_log=str(log)).generate_until([inst("SECRET-PROMPT", {"until": ["\n"]})])
    raw = log.read_text()
    assert "SECRET-PROMPT" not in raw and "SECRET-ANSWER" not in raw
    rec = read_records(log)[0]
    assert "disclosure" not in rec and "returned_text" not in rec["harness"]
    s = verify_file(log, keys=keys)
    assert s.all_ok and set(s.outcomes[0].levels) == {"L1"}


def test_include_text_opt_in(fake, tmp_path, keys):
    log = tmp_path / "r.jsonl"
    make_lm(fake, receipt_log=str(log), include_text=True).generate_until([inst("a")])
    rec = read_records(log)[0]
    assert rec["disclosure"]["messages"] == [{"role": "user", "content": "a"}] and "returned_text" in rec["harness"]
    s = verify_file(log, keys=keys)
    assert s.all_ok and set(s.outcomes[0].levels) == {"L1", "disclosure"}


def test_tampering_is_detected(fake, tmp_path, keys):
    log = tmp_path / "r.jsonl"
    make_lm(fake, receipt_log=str(log), include_text="true").generate_until([inst("a"), inst("b")])
    recs = read_records(log)
    recs[1]["disclosure"]["output_text"] = "forged"
    recs[0]["receipt"]["output_tokens"] = 99
    bad = tmp_path / "bad.jsonl"
    bad.write_text("\n".join(json.dumps(r) for r in recs))
    s = verify_file(bad, keys=keys)
    assert (s.ok, s.failed) == (0, 2)
    assert "signature does not verify" in " ".join(s.outcomes[0].errors)
    assert "output_text_hash mismatch" in " ".join(s.outcomes[1].errors)


def test_retries_only_when_no_answer_was_produced(fake):
    sleeps = []
    lm = make_lm(fake, _sleep=sleeps.append, max_retries=2)
    fake.errors = [(429, "rate_limit_error", {"Retry-After": "3"}), (503, "service_unavailable", {})]
    assert lm.generate_until([inst("a")])
    assert len(fake.requests) == 3 and sleeps[0] == 3.0 and len(sleeps) == 2

    fake.requests.clear()
    fake.errors = [(503, "service_unavailable", {})] * 5
    with pytest.raises(idemcore.ServiceUnavailableError):
        lm.generate_until([inst("a")])
    assert len(fake.requests) == 3   # first try + 2 retries

    fake.requests.clear()
    fake.errors = [(429, "insufficient_quota", {})]
    with pytest.raises(idemcore.InsufficientQuotaError):
        lm.generate_until([inst("a")])
    assert len(fake.requests) == 1   # quota is final, never retried


def test_auth_error_is_final(fake):
    lm = IdemcoreLM(model="m", base_url=fake.base_url, api_key="wrong")
    with pytest.raises(idemcore.AuthenticationError):
        lm.generate_until([inst("a")])
    assert len(fake.requests) == 1


def test_concurrent_requests_keep_order_and_all_get_receipts(fake, tmp_path, keys):
    log = tmp_path / "r.jsonl"
    lm = make_lm(fake, num_concurrent=4, receipt_log=str(log))
    qs = [f"question {i}" for i in range(12)]
    out = lm.generate_until([inst(q, doc_id=i) for i, q in enumerate(qs)])
    assert out == [default_answer([{"role": "user", "content": q}]) for q in qs]
    recs = read_records(log)
    assert len({r["receipt_id"] for r in recs}) == 12
    assert sorted(r["context"]["doc_id"] for r in recs) == list(range(12))
    assert verify_file(log, keys=keys).ok == 12


def test_configuration_errors(monkeypatch, fake):
    with pytest.raises(ValueError, match="model"):
        IdemcoreLM(base_url=fake.base_url)
    with pytest.raises(ValueError, match="privacy"):
        make_lm(fake, privacy="public")
    with pytest.raises(ValueError, match="max_gen_toks"):
        make_lm(fake, max_gen_toks=5000)
    monkeypatch.delenv("IDEMCORE_API_KEY")
    with pytest.raises(RuntimeError, match="IDEMCORE_API_KEY"):
        IdemcoreLM(model="m", base_url=fake.base_url)
