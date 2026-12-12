"""Demonstrate explicit tool grants and bounded policy execution without network access."""

from coai.harness import Action, AgentHarness, Event


def choose(prompt: str, events: tuple[Event, ...]) -> Action | str:
    """A deterministic policy can be replaced by a model adapter with the same contract."""
    if not events:
        return Action("lookup", {"name": prompt})
    last = events[-1]
    if last.outcome == "ok":
        return last.observation
    return "No permitted answer"


def main() -> None:
    glossary = {"GQA": "Grouped-query attention", "MLA": "Multi-head latent attention"}
    harness = AgentHarness(
        {"lookup": lambda name: glossary[name]},
        authorize=lambda request: request.arguments.get("name") in glossary,
        max_steps=3, max_calls=1,
    )
    for prompt in ("GQA", "unknown"):
        print(harness.run(prompt, choose))
    repeated = harness.run("MLA", lambda prompt, trace: Action("lookup", {"name": prompt}))
    print("Repeated request:", repeated.reason, repeated.calls)


if __name__ == "__main__":
    main()
