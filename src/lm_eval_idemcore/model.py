# SPDX-License-Identifier: Apache-2.0
"""`--model idemcore`: an lm-evaluation-harness `LM` for the Idemcore chat API.

Contract (public docs, https://idemcore.net/docs, and the public `idemcore` SDK):

* `POST {base_url}/v1/chat/completions`, `Authorization: Bearer <key>`, OpenAI-shaped;
* greedy decoding only (`temperature` omitted or 0, one choice), `max_tokens` 1..2048;
* every answer has a signed receipt in the response body at `idemcore.receipt`.

Only `generate_until` tasks are supported: the API returns no token log-probabilities, so
`loglikelihood` / `loglikelihood_rolling` raise a clear error. Each request's receipt is appended to a JSONL
receipt log (`receipt_log=...`) together with the task name, document id and repeat index, and can be
checked offline with `lm-eval-idemcore receipts.jsonl`.
"""
from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import idemcore
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model

from .receipts import ReceiptLog, record_from_result

logger = logging.getLogger(__name__)

API_KEY_VAR = "IDEMCORE_API_KEY"
MAX_TOKENS_LIMIT = 2048
_UNSUPPORTED_GEN_KWARGS = ("top_p", "top_k", "min_p", "seed", "repetition_penalty", "frequency_penalty",
                           "presence_penalty", "logit_bias", "num_return_sequences", "n", "best_of")


class IdemcoreChatStr(NamedTuple):
    """A chat history encoded as JSON, returned by `apply_chat_template` (same idea as lm-eval's JsonChatStr)."""

    prompt: str

    def encode(self, encoding: str) -> bytes:
        return self.prompt.encode(encoding)


def _truncate_at_until(text: str, until: List[str]) -> Tuple[str, bool]:
    """Cut `text` at the earliest stop string. Greedy decoding makes this equal to stopping there."""
    cut = None
    for s in until:
        if s:
            i = text.find(s)
            if i != -1 and (cut is None or i < cut):
                cut = i
    return (text, False) if cut is None else (text[:cut], True)


@register_model("idemcore")
class IdemcoreLM(LM):
    """Idemcore backend. Example: `lm-eval run --model idemcore --model_args model=MODEL_ID,receipt_log=r.jsonl ...`."""

    def __init__(
        self,
        model: str | None = None,
        pretrained: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        privacy: str = "hash_only",
        receipt_log: str | None = None,
        include_text: bool | str = False,
        max_gen_toks: int = 256,
        num_concurrent: int = 1,
        max_retries: int = 3,
        timeout: float = 180.0,
        batch_size: Any = None,       # accepted because lm-eval always passes it; requests are sent one by one
        max_batch_size: Any = None,
        device: Any = None,
        _client: Any = None,
        _sleep: Callable[[float], None] = time.sleep,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.model = model or pretrained
        if not self.model:
            raise ValueError("pass the Idemcore model id: --model_args model=<id> (list them with GET /v1/models)")
        if kwargs:
            logger.warning("idemcore: ignoring unknown model args: %s", ", ".join(sorted(kwargs)))
        if privacy not in ("hash_only", "full"):
            raise ValueError("privacy must be 'hash_only' or 'full'")
        if not 1 <= int(max_gen_toks) <= MAX_TOKENS_LIMIT:
            raise ValueError(f"max_gen_toks must be 1..{MAX_TOKENS_LIMIT} for the Idemcore API")
        self.privacy = privacy
        self.include_text = include_text in (True, "true", "True", "1")
        self.max_gen_toks = int(max_gen_toks)
        self.num_concurrent = max(1, int(num_concurrent))
        self.max_retries = max(0, int(max_retries))
        self._sleep = _sleep
        key = api_key or os.environ.get(API_KEY_VAR)
        if _client is None and not key:
            raise RuntimeError(f"Idemcore API key not found: set {API_KEY_VAR} or pass api_key")
        # max_retries=0 in the SDK: this class owns the retry policy (only errors that mean "no answer was produced")
        self._client = _client or idemcore.Idemcore(key, base_url=base_url, timeout=float(timeout), max_retries=0)
        self._receipts = ReceiptLog(receipt_log) if receipt_log else None
        self._warned: set[str] = set()

    # ------------------------------------------------------------------ chat template
    @property
    def tokenizer_name(self) -> str:
        return f"idemcore-chat/{self.model}"

    def chat_template(self, chat_template: bool | str = False) -> str:
        return ""  # the API applies the model's own chat template server-side

    def apply_chat_template(self, chat_history: List[Dict[str, str]], add_generation_prompt: bool = True) -> Any:
        if not add_generation_prompt:
            raise NotImplementedError("the Idemcore chat API cannot continue a partial assistant message")
        return IdemcoreChatStr(json.dumps(chat_history, ensure_ascii=False))

    # ------------------------------------------------------------------ unsupported request types
    def loglikelihood(self, requests: List[Instance], disable_tqdm: bool = False):
        raise NotImplementedError(
            "The Idemcore API returns no log-probabilities, so loglikelihood tasks (e.g. multiple-choice scored by "
            "likelihood) are not supported. Use generate_until tasks.")

    def loglikelihood_rolling(self, requests: List[Instance], disable_tqdm: bool = False):
        raise NotImplementedError("The Idemcore API returns no log-probabilities; rolling loglikelihood is not supported.")

    # ------------------------------------------------------------------ generation
    @staticmethod
    def _messages(context: Any) -> List[Dict[str, str]]:
        if isinstance(context, IdemcoreChatStr) or hasattr(context, "prompt"):
            return json.loads(context.prompt)
        if isinstance(context, str):
            # the API is chat-only: a plain prompt is sent as one user message
            return [{"role": "user", "content": context}]
        raise TypeError(f"unsupported context type {type(context).__name__}")

    def _gen_params(self, gen_kwargs: Dict[str, Any]) -> Tuple[int, List[str]]:
        gk = dict(gen_kwargs or {})
        temp = gk.pop("temperature", 0)
        if temp not in (None, 0, 0.0) or gk.pop("do_sample", False):
            raise ValueError("Idemcore decodes greedily: use temperature=0 and do_sample=False in generation_kwargs")
        until = gk.pop("until", None) or []
        if isinstance(until, str):
            until = [until]
        max_toks = int(gk.pop("max_gen_toks", gk.pop("max_tokens", self.max_gen_toks)))
        for name in _UNSUPPORTED_GEN_KWARGS:
            if gk.pop(name, None) is not None and name not in self._warned:
                self._warned.add(name)
                logger.warning("idemcore: generation kwarg %r is not supported by the API and is not sent", name)
        if gk:
            logger.warning("idemcore: ignoring generation kwargs %s", sorted(gk))
        return min(max(max_toks, 1), MAX_TOKENS_LIMIT), list(until)

    def _chat_with_retry(self, messages: List[Dict[str, str]], max_tokens: int) -> "idemcore.ChatResult":
        attempt = 0
        while True:
            try:
                return self._client.chat(messages, model=self.model, max_tokens=max_tokens, privacy=self.privacy)
            except (idemcore.RateLimitError, idemcore.ServiceUnavailableError, idemcore.APIConnectionError) as e:
                # 'insufficient_quota' is a separate class, so it is not retried; no answer was produced here
                if attempt >= self.max_retries:
                    raise
                attempt += 1
                wait = getattr(e, "retry_after", None)
                if wait is None:
                    wait = e.headers.get("retry-after") if hasattr(e, "headers") else None
                try:
                    delay = float(wait) if wait is not None else min(2.0 ** attempt, 30.0)
                except ValueError:
                    delay = min(2.0 ** attempt, 30.0)
                logger.warning("idemcore: %s; retry %d/%d in %.1fs", type(e).__name__, attempt, self.max_retries, delay)
                self._sleep(min(delay, 60.0))

    def _one(self, req: Instance) -> str:
        context, gen_kwargs = req.args[0], req.args[1] if len(req.args) > 1 else {}
        max_tokens, until = self._gen_params(gen_kwargs)
        messages = self._messages(context)
        result = self._chat_with_retry(messages, max_tokens)
        text, truncated = _truncate_at_until(result.text, until)
        if self._receipts is not None:
            rec = record_from_result(
                result,
                context={"task": req.task_name, "doc_id": req.doc_id, "repeat_idx": req.idx,
                         "request_type": getattr(req, "request_type", "generate_until")},
                include_text=self.include_text)
            # the receipt commits to the model's full answer; the harness may cut it at its stop strings
            rec["harness"] = {"until": until, "truncated_at_until": truncated}
            if self.include_text:
                rec["harness"]["returned_text"] = text
            self._receipts.append(rec)
        return text

    def generate_until(self, requests: List[Instance], disable_tqdm: bool = False) -> List[str]:
        reqs = list(requests)
        if self.num_concurrent == 1:
            return [self._one(r) for r in reqs]
        with ThreadPoolExecutor(max_workers=self.num_concurrent) as ex:
            return list(ex.map(self._one, reqs))  # map keeps request order
