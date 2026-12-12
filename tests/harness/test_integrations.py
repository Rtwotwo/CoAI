"""Native token-ID transport fixtures and ordered, deny-by-default capability hooks."""

import pytest

from coai.harness import Action, AgentPlugin, SGLangBackend, compose_agent, replay_trace


def test_native_sglang_transport_selects_completion_only():
    sent = []

    def transport(request):
        sent.append(request)
        ids = request["input_ids"]
        if request.get("return_logprob"):
            entries = [[None, ids[0], None]] + [[-i / 10, i, None] for i in ids[1:]]
            return {"meta_info": {"input_token_logprobs": entries}}
        return {"output_ids": [4, 2, 6]}

    backend = SGLangBackend("http://127.0.0.1:30000", transport=transport)
    assert backend.scores((1, 2), ((3,), (4, 5))) == pytest.approx([-0.3, -0.9])
    assert backend.generate((1, 2), 3, 2) == (4, 2)
    assert sent[0]["sampling_params"]["max_new_tokens"] == 0
    assert sent[2]["sampling_params"]["ignore_eos"]
    assert backend.url.endswith("/generate")


def test_native_sglang_rejects_unaligned_response():
    backend = SGLangBackend(
        "http://localhost:30000",
        transport=lambda req: {"meta_info": {"input_token_logprobs": [[-0.5, 0]]}},
    )
    with pytest.raises(ValueError, match="differ"):
        backend.scores((1,), ((3,),))


def test_plugin_hook_order_and_replay():
    calls = []
    events = []
    tool = AgentPlugin("math", tools={"square": lambda n: calls.append(n) or str(n*n)})
    gate = AgentPlugin("permissions", before_tool=lambda action: action.arguments["n"] > 0)
    tracer = AgentPlugin(
        "trace", after_tool=lambda e: events.append(e.outcome),
        on_finish=lambda result: events.append(result.reason),
    )

    def policy(prompt, history):
        if len(history) == 2:
            return history[-1].observation
        return Action("square", {"n": 3 if history else -1})

    result = compose_agent(tool, gate, tracer).run("square", policy)
    assert events == ["denied", "ok", "final"] and result.calls == 1
    assert replay_trace("square", policy, result) == "9"
    assert calls == [3]
    with pytest.raises(ValueError):
        compose_agent(tool, AgentPlugin("custom", tools=tool.tools))
