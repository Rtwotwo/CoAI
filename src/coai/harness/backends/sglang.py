"""Explicit SGLang native /generate adapter for token-ID evaluation."""

from collections.abc import Callable
import json
import math
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ..tasks.cases import Tokens


class _NoRedirect(HTTPRedirectHandler):
    """Never forward an evaluation payload to a different endpoint."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class SGLangBackend:
    """Send tokenized cases to a caller-selected SGLang native endpoint.

    The URL identifies the server root. The adapter uses non-streaming
    /generate with input IDs, so client and server must agree on vocabulary.
    The optional transport accepts one JSON-compatible request dictionary
    and returns a decoded response, allowing deterministic offline tests.
    """

    def __init__(
        self, endpoint: str, *, timeout: float = 30.,
        transport: Callable[[dict], dict] | None = None,
    ):
        parsed = urlsplit(endpoint)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None:
            raise ValueError("Supply an explicit HTTP(S) server root without embedded credentials")
        if parsed.query or parsed.fragment or not 0 < timeout < math.inf:
            raise ValueError("Invalid endpoint or timeout")
        self.url = endpoint.rstrip("/") + "/generate"
        self.timeout, self.transport = timeout, transport

    def _request(self, payload: dict) -> dict:
        """Submit one request. Errors propagate without silently switching backends."""
        if self.transport is not None:
            result = self.transport(payload)
        else:
            request = Request(
                self.url, data=json.dumps(payload, allow_nan=False).encode(),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with build_opener(_NoRedirect).open(request, timeout=self.timeout) as response:
                result = json.load(response)
        if not isinstance(result, dict) or result.get("error") is not None:
            raise ValueError("Expected a successful single-request SGLang response")
        return result

    def scores(self, prompt: Tokens, completions: tuple[Tokens, ...]) -> list[float]:
        """Sum only the aligned continuation entries from input_token_logprobs."""
        if not prompt or not completions or not all(completions):
            raise ValueError("Provide a prompt and nonempty completions")
        results = []
        for choice in completions:
            ids = prompt + choice
            response = self._request({
                "input_ids": list(ids), "stream": False,
                "return_logprob": True, "logprob_start_len": 0,
                "sampling_params": {"temperature": 0.0, "max_new_tokens": 0},
            })
            entries = response.get("meta_info", {}).get("input_token_logprobs")
            if not isinstance(entries, list) or len(entries) not in (len(ids), len(ids) - 1):
                raise ValueError("SGLang did not return aligned input token log probabilities")
            # Some versions include a null score for the first prompt ID.
            # Others omit that unscorable row. The continuation is always a suffix.
            selected = entries[-len(choice):]
            scores = []
            for token, entry in zip(choice, selected):
                if (not isinstance(entry, (list, tuple)) or len(entry) < 2 or entry[1] != token
                        or type(entry[0]) not in (float, int) or not math.isfinite(entry[0])):
                    raise ValueError("SGLang continuation token IDs or log probabilities differ")
                scores.append(entry[0])
            results.append(math.fsum(scores))
        return results

    def generate(self, prompt: Tokens, length: int, eos: int | None) -> Tokens:
        """Use greedy decoding and enforce the suite's EOS rather than server defaults."""
        if not prompt or length < 0:
            raise ValueError("Invalid prompt or generation horizon")
        if not length:
            return ()
        result = self._request({
            "input_ids": list(prompt), "stream": False,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": length, "ignore_eos": True},
        })
        ids = result.get("output_ids")
        if not isinstance(ids, list) or len(ids) > length or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("Expected output_ids from the SGLang native API")
        if eos is not None and eos in ids:
            ids = ids[:ids.index(eos) + 1]
        return tuple(ids)
