# lm-eval-idemcore

A [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) model backend (`--model idemcore`) for the
[Idemcore](https://idemcore.net) API. Idemcore decodes greedily and returns a **signed receipt with every answer**; this backend
sends each `generate_until` request to Idemcore and writes the receipt of every request to a JSONL log, with the task name, document id and repeat index,
so a finished evaluation can be re-checked offline.

> Version 0.1.1. Unit-tested on Python 3.13 with `lm_eval` 0.4.13 and main against a local fake of the API, and smoke-tested live against `https://api.idemcore.net`
> on 2026-12-17 (model `qwen3.8-27b-idna`, 5-question smoke task; receipts passed L1 with the bundled keys and L2, and the disclosure check when text was included).

## Install and use

```bash
pip install lm-eval-idemcore                     # pulls lm_eval and the idemcore SDK
export IDEMCORE_API_KEY=...                      # optional: IDEMCORE_BASE_URL (default https://api.idemcore.net)

lm-eval-idemcore run --model idemcore \
    --model_args model=<MODEL_ID>,receipt_log=receipts.jsonl \
    --include_path examples/tasks --tasks idemcore_smoke_qa --log_samples --output_path out/

lm-eval-idemcore verify receipts.jsonl           # offline check; exit code 1 if any receipt fails
```

`<MODEL_ID>` is an id from `GET /v1/models` for your key. `lm-eval-idemcore run` registers the backend and then hands all remaining arguments to lm-eval's own `lm-eval run`,
so it works with every lm-eval release. On lm-eval versions that load plugins from entry points (this package declares one in the `lm_eval.models` group, see lm-eval's `docs/plugins.md`;
checked against lm-eval main, not in the 0.4.13 release) you can also call `lm-eval run --model idemcore ...` directly, or pass `--plugins lm_eval_idemcore.model`.
Add `--apply_chat_template` (and `--fewshot_as_multiturn`) for chat-style few-shot prompts; without it, each prompt is sent as one user message because the API is chat-only.

### Model args

| Arg | Default | Meaning |
|---|---|---|
| `model` | required | Idemcore model id |
| `base_url` | SDK default | API base URL |
| `privacy` | `hash_only` | Idemcore privacy mode: `hash_only` or `full` |
| `receipt_log` | none | JSONL file that receives one record per request |
| `include_text` | `false` | **Opt in** to also store prompt messages, salt, output token ids and the full answer in the receipt log, enabling the prompt/answer commitment check. By default the receipt log is hash-only: signed receipts and context, no prompt or answer text |
| `max_gen_toks` | `256` | Default `max_tokens` (1–2048, the documented range) |
| `num_concurrent` | `1` | Parallel requests (results keep request order) |
| `max_retries` | `3` | Retries for 429 rate limits, 503 and connection errors only (honours `Retry-After`); quota, auth and invalid-request errors are final |
| `timeout` | `180` | Seconds per request |

## Receipt log

One JSON object per line (`idemcore-eval-receipts/v1`, this package's own container): `context` (`task`, `doc_id`, `repeat_idx`), `receipt_id`, the signed
`receipt` exactly as the API returned it, `model`, `usage`, and `harness` (the `until` strings and whether the harness cut the answer). With `include_text=true` it also has `disclosure` (prompt messages, salt, output token ids, answer text) and the returned text. **By default no prompt or answer text is written.**
The receipt commits to the model's **full** answer; lm-eval's `until` stop strings are applied client-side afterwards, which for greedy decoding gives the same text as stopping there.

`lm-eval-idemcore verify receipts.jsonl` runs, with the public SDK's verifier:

* **L1** – receipt format and Ed25519 signature against the public keys bundled with the SDK (or `--keys-file` with the JWKS from `GET /v1/keys`);
* **disclosure** (only for logs written with `include_text=true`) – stored prompt, output token ids and answer text against the salted commitments in the receipt;
* **L2** (`--fetch-log`; needs `IDEMCORE_API_KEY` with `receipts:read`) – the hash chain against the public token log from `GET /v1/receipts/{id}/log`.

## What is and is not supported

* **`generate_until` tasks only.** The API returns no log-probabilities, so `loglikelihood` / `loglikelihood_rolling` tasks raise a clear `NotImplementedError`.
* Greedy decoding: `temperature` 0 / `do_sample: false`. Other sampling settings raise; `top_p`, `top_k`, `seed` etc. are not sent (a warning is logged).
* The same request on the same model gives the same answer, bit for bit, on the same hardware setup. Receipts let a third party check which model and engine build produced an answer and that the
  logged prompt and answer match what was signed.

## Develop

```bash
pip install -e ".[dev]"
pytest        # unit tests use a local fake of the API; no key, no network
```

License: Apache-2.0.
