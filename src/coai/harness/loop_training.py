"""End-to-end FP32 training comparison for two depth-recurrent decoders.

https://arxiv.org/abs/2502.05171
https://arxiv.org/abs/2510.25741
https://pytorch.org/docs/stable/checkpoint.html
"""

from dataclasses import asdict

import torch

from ..models.language.huginn import HuginnConfig, HuginnForCausalLM
from ..models.language.ouro import OuroConfig, OuroForCausalLM
from .loss_benchmark import LossBenchmarkConfig
from .training_benchmark import measure_training_loss


def _network(name, steps, recompute, config):
    common = dict(vocab_size=config.vocab, intermediate_size=3 * config.width,
                  gradient_checkpointing=recompute)
    if name == "huginn_raven":
        return HuginnForCausalLM(HuginnConfig(
            n_embd=config.width, n_heads=4, block_size=config.tokens + 1,
            mean_recurrence=steps, mean_backprop_depth=steps, **common,
        ))
    return OuroForCausalLM(OuroConfig(
        hidden_size=config.width, num_attention_heads=4, total_ut_steps=steps,
        max_position_embeddings=config.tokens + 1, **common,
    ))


def _run_family(name, steps, config, tokens, tile, device):
    """Allocate one network at a time and hold the gradient oracle on CPU."""
    source = _network(name, steps, False, config)
    noise = (source.initialize_state(source.embedding(tokens.cpu())).to(device)
             if name == "huginn_raven" else None)
    results = []
    oracle = None
    for checkpoint in (False, True):
        model = _network(name, steps, checkpoint, config)
        model.load_state_dict(source.state_dict())
        model.to(device).train()
        options = (dict(num_steps=steps, backward_steps=steps, input_states=noise)
                   if noise is not None else dict(loss_mode="pretrain"))
        params = tuple(model.parameters())
        names = ["loss", *[key for key, _ in model.named_parameters()]]

        def compare(loss, gradients):
            nonlocal oracle
            if any(g is None for g in gradients):
                raise AssertionError("Missing gradients in the full-depth experiment")
            observed = [t.detach().to(device="cpu", copy=True) for t in (loss, *gradients)]
            if oracle is None:
                oracle = observed
            worst = 0.
            for field, got, ref in zip(names, observed, oracle):
                torch.testing.assert_close(got, ref, rtol=2e-4, atol=5e-6,
                                           msg=lambda detail: f"{name} {field}: {detail}")
                if field != "loss":
                    worst = max(worst, float((got - ref).abs().max()))
            return True, {"loss_error": float((observed[0] - oracle[0]).abs()),
                          "max_gradient_error": worst, "parameter_tensors": len(gradients)}

        for backend in (("dense", "tiled", "cuda") if device.type == "cuda" else ("dense", "tiled")):
            def objective():
                return model.loss(tokens, backend=backend, **tile, **options)

            result = measure_training_loss(config, params, objective, compare, tokens=config.tokens)
            results.append(dict(model=name, steps=steps, checkpoint=checkpoint, backend=backend, **result))
        del params, model
    return results


def benchmark_loop_training(
    config: LossBenchmarkConfig, *, families=("huginn_raven", "ouro"), depths=(2, 4),
    token_chunk_size=256, vocab_chunk_size=4096,
):
    """Compare forward plus backward on complete models with fixed weights.

    For each model and depth use dense training without checkpointing as
    the numerical reference. The reference must fit on the selected device.
    The input contains one extra token so exactly config.tokens transitions
    are supervised. Include optimizer-independent gradient allocations and
    exclude optimizer steps, data loading and validation from timing.
    """
    families, depths = tuple(families), tuple(depths)
    if not families or not set(families) <= {"huginn_raven", "ouro"}:
        raise ValueError("Choose at least one of huginn_raven and ouro")
    if config.width % 8 or config.vocab < 2:
        raise ValueError("Use width divisible by eight and at least two vocabulary classes")
    if not depths or any(type(n) is not int or n < 1 for n in (*depths, token_chunk_size, vocab_chunk_size)):
        raise ValueError("Expected positive depths and tile sizes")
    if config.warmup < 1:
        raise ValueError("Warm up each path at least once to exclude kernel compilation")
    device = torch.device(config.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose CPU or NVIDIA CUDA")
    tile = dict(token_chunk_size=token_chunk_size, vocab_chunk_size=vocab_chunk_size)
    results = []
    # Construct parameters and the shared noise on the CPU. Benchmarking
    # should not change the caller's RNG stream or initialize other GPUs.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        tokens = torch.randint(config.vocab, (1, config.tokens + 1)).to(device)
        for name in families:
            for steps in depths:
                torch.random.default_generator.manual_seed(config.seed)
                results.extend(_run_family(name, steps, config, tokens, tile, device))
    return dict(config=asdict(config), tile=tile, torch_version=str(torch.__version__),
                device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                matmul_precision=torch.get_float32_matmul_precision(),
                cuda_version=torch.version.cuda, results=results)
