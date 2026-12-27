"""Offline index of representative algorithms and their implementation boundaries.

Every entry names a Python symbol shipped in the distribution. A model type
is present only for locally registered architectures. Dates refer to public
milestones rather than dates of implementation in CoAI.
"""

from dataclasses import dataclass
from typing import Literal

from .models.auto.configuration_auto import BUILTIN_PACKAGES
from .nn.attention import list_attention


@dataclass(frozen=True)
class Milestone:
    """An importable entry point and the scope of its public implementation."""

    series: str
    year: int
    name: str
    kind: Literal["local", "mechanism", "hosted"]
    entrypoint: str
    source: str
    model_type: str | None = None
    api_model: str | None = None


def _paper(identifier: str) -> str:
    return f"https://arxiv.org/abs/{identifier}"


def _model(series, year, name, family, symbol, source):
    model_type = family if family in BUILTIN_PACKAGES else f"coai_{family}"
    package = BUILTIN_PACKAGES[model_type]
    return Milestone(series, year, name, "local", f"{package}:{symbol}", source, model_type=model_type)


def _part(series, year, name, path, source):
    return Milestone(series, year, name, "mechanism", f"coai.{path}", source)


def _api(year, name, model):
    return Milestone("gpt", year, name, "hosted", "coai.harness:ResponsesHarness",
                     f"https://developers.openai.com/api/docs/models/{model}", api_model=model)


_INDEX = (
    _part("generation", 2022, "ReAct tool loop", "harness.agent:generate_agent", _paper("2210.03629")),
    _part("generation", 2022, "Speculative decoding", "generation:speculative_generate", _paper("2211.17192")),
    _model("generation", 2023, "LLaVA 1.5", "llava", "LlavaForConditionalGeneration", _paper("2310.03744")),
    _model("generation", 2024, "LLaVA-NeXT", "llava_next", "LlavaNextForConditionalGeneration",
           "https://llava-vl.github.io/blog/2024-01-30-llava-next/"),
    _model("generation", 2024, "LLaVA-NeXT-Video", "llava_next_video", "LlavaNextVideoForConditionalGeneration",
           "https://llava-vl.github.io/blog/2024-04-30-llava-next-video/"),
    _model("generation", 2024, "Moshi", "moshi", "MoshiForConditionalGeneration", _paper("2410.00037")),
    _part("generation", 2024, "Top-k sparse autoencoder", "nn.interpretability:TopKSparseAutoencoder",
          "https://github.com/openai/sparse_autoencoder"),
    _part("generation", 2025, "Cross-layer transcoder", "nn.interpretability:CrossLayerTranscoder",
          "https://transformer-circuits.pub/2025/attribution-graphs/methods.html"),
    _model("generation", 2025, "Wan2.1", "wan", "WanForVideoGeneration", "https://github.com/Wan-Video/Wan2.1"),
    _model("generation", 2025, "Gemma 3 text", "gemma3_text", "Gemma3ForCausalLM", _paper("2503.19786")),
    _model("generation", 2025, "Gemma 3 vision", "gemma3", "Gemma3ForConditionalGeneration", _paper("2503.19786")),
    _model("generation", 2025, "SmolVLM", "smolvlm", "SmolVLMForConditionalGeneration", _paper("2504.05299")),
    _model("generation", 2025, "Llama 4 text", "llama4_text", "Llama4ForCausalLM",
           "https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llama4"),
    _model("generation", 2025, "Llama 4 Scout and Maverick", "llama4", "Llama4ForConditionalGeneration",
           "https://github.com/meta-llama/llama-models/tree/main/models/llama4"),
    _model("generation", 2025, "Mistral Small 3.1", "mistral3", "Mistral3ForImageTextToText",
           "https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503"),
    _model("generation", 2025, "Ministral 3", "ministral3_vl", "Ministral3ForImageTextToText",
           "https://mistral.ai/news/mistral-3"),
    _model("generation", 2025, "Ouro", "ouro", "OuroForCausalLM", _paper("2510.25741")),
    _model("generation", 2025, "Huginn-0125", "huginn_raven", "HuginnForCausalLM", _paper("2502.05171")),
    _model("generation", 2026, "HRM-Text", "hrm_text", "HrmTextForCausalLM",
           "https://huggingface.co/sapientinc/HRM-Text-1B"),
    _model("generation", 2026, "LoopVL", "loopvl", "LoopVLForConditionalGeneration", _paper("2609.38426")),
    _part("jepa", 2018, "CPC precursor", "models.jepa.cpc:ContrastivePredictiveCoding", _paper("1807.03748")),
    _model("jepa", 2023, "DreamerV3 (RSSM comparison)", "dreamer", "DreamerModel", _paper("2301.04104")),
    _model("jepa", 2023, "I-JEPA", "ijepa", "IJepaForPreTraining", "https://github.com/facebookresearch/ijepa"),
    _model("jepa", 2024, "V-JEPA", "vjepa", "VJEPAForPreTraining", "https://github.com/facebookresearch/jepa"),
    _part("jepa", 2025, "V-JEPA 2 action prediction", "models.jepa.vjepa:ActionConditionedPredictor",
          "https://github.com/facebookresearch/vjepa2"),
    _part("jepa", 2025, "LLM-JEPA", "models.jepa.llm_jepa:LLMJEPA", _paper("2509.14252")),
    _model("jepa", 2025, "V-JEPA 2-AC", "vjepa2_ac", "VJEPA2ACModel", _paper("2506.09985")),
    _model("jepa", 2025, "LeJEPA", "lejepa", "LeJEPAForPreTraining", _paper("2511.08544")),
    _model("jepa", 2025, "VL-JEPA", "vljepa", "VLJEPAForPreTraining", _paper("2512.10942")),
    _model("jepa", 2026, "LeWorldModel (LeWM)", "lewm", "LeWMModel", _paper("2603.19312")),
    _model("jepa", 2026, "V-JEPA 2.1", "vjepa21", "VJEPA21ForPreTraining", _paper("2603.14482")),
    _model("jepa", 2026, "P-JEPA", "pjepa", "PJEPAForPreTraining", _paper("2606.23256")),
    _model("jepa", 2026, "M-JEPA", "mjepa", "MJEPAForPreTraining", _paper("2606.25225")),
    _model("jepa", 2026, "Music-JEPA", "music_jepa", "MusicJEPAForPreTraining", _paper("2607.22000")),
    _model("jepa", 2026, "LeWAM", "lewam", "LeWAMModel", _paper("2610.12818")),
    _model("jepa", 2026, "H-JEPA", "hjepa", "HJEPAModel", _paper("2610.06805")),
    _model("gpt", 2018, "GPT-1", "gpt1", "GPT1ForCausalLM", "https://github.com/openai/finetune-transformer-lm"),
    _model("gpt", 2019, "GPT-2", "gpt2", "GPT2ForCausalLM", "https://github.com/openai/gpt-2"),
    _model("gpt", 2020, "GPT-3", "gpt3", "GPT3ForCausalLM", _paper("2005.14165")),
    _part("gpt", 2022, "InstructGPT PPO stage", "rl:PPOTrainer", _paper("2203.02155")),
    _api(2025, "GPT-4.1", "gpt-4.1"),
    _model("gpt", 2025, "gpt-oss", "gpt_oss", "GptOssForCausalLM", "https://github.com/openai/gpt-oss"),
    _api(2025, "GPT-5", "gpt-5"),
    _api(2026, "GPT-6 Astra", "gpt-6-astra"),
    _api(2026, "GPT-6.3 Astra", "gpt-6.3-astra"),
    _model("chinese_llm", 2024, "Qwen2", "qwen2", "Qwen2ForCausalLM", _paper("2407.10671")),
    _model("chinese_llm", 2024, "DeepSeek-V3", "deepseek_v3", "DeepseekV3ForCausalLM", _paper("2412.19437")),
    _model("chinese_llm", 2025, "InternVL3", "internvl", "InternVLForConditionalGeneration",
           "https://huggingface.co/OpenGVLab/InternVL3-1B-hf"),
    _part("chinese_llm", 2025, "MiniMax Lightning", "nn.attention:MiniMaxLightningAttention", _paper("2501.08313")),
    _model("chinese_llm", 2025, "GLM-4-0414", "glm4", "Glm4ForCausalLM",
           "https://huggingface.co/zai-org/GLM-4-9B-0414"),
    _model("chinese_llm", 2025, "MiniMax-M2", "minimax_m2", "MiniMaxM2ForCausalLM",
           "https://huggingface.co/MiniMaxAI/MiniMax-M2"),
    _model("chinese_llm", 2025, "Qwen2.5-VL", "qwen2_5_vl", "Qwen2_5_VLForConditionalGeneration",
           _paper("2502.13923")),
    _model("chinese_llm", 2025, "Qwen3", "qwen3", "Qwen3ForCausalLM", _paper("2505.09388")),
    _model("chinese_llm", 2025, "Qwen3 MoE", "qwen3_moe", "Qwen3MoeForCausalLM",
           "https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json"),
    _model("chinese_llm", 2025, "Qwen3-VL", "qwen3_vl", "Qwen3VLForConditionalGeneration",
           _paper("2511.21631")),
    _model("chinese_llm", 2025, "Kimi K2", "kimi_k2", "KimiK2ForCausalLM", _paper("2507.20534")),
    _part("chinese_llm", 2025, "Kimi Linear", "nn.attention:KimiDeltaAttention", _paper("2510.26692")),
    _part("chinese_llm", 2025, "DeepSeek V3.2 indexer", "nn.attention:LightningIndexer",
          "https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp"),
    _model("chinese_llm", 2026, "GLM-5.4 text study", "coai_glm_loop", "GlmLoopForCausalLM",
           "https://huggingface.co/zai-org/GLM-5.4"),
    _model("chinese_llm", 2026, "Qwen3.5 MoE Vision", "qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration",
           "https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json"),
    _model("chinese_llm", 2026, "Qwen3.5 Vision", "qwen3_5", "Qwen3_5ForConditionalGeneration",
           "https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json"),
    _model("chinese_llm", 2026, "Qwen3.5 Text", "qwen3_5_text", "Qwen3_5ForCausalLM",
           "https://huggingface.co/Qwen/Qwen3.5-0.8B"),
    _model("chinese_llm", 2026, "Qwen3.5 MoE Text", "qwen3_5_moe_text", "Qwen3_5MoeForCausalLM",
           "https://huggingface.co/Qwen/Qwen3.5-35B-A3B"),
    _part("chinese_llm", 2026, "DeepSeek CSA2", "nn.attention:DeepSeekCSA2",
          "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py"),
    _part("chinese_llm", 2026, "Qwen Gated DeltaNet", "nn.attention:QwenGatedDeltaNet",
          "https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py"),
    _part("chinese_llm", 2026, "MiniMax MSA2", "nn.attention:MiniMaxSparseAttention2",
          "https://github.com/MiniMax-AI/MSA"),
    *sorted((
        *(_part("attention", spec.year, spec.label, f"nn.attention:{spec.symbol}", spec.source)
          for spec in list_attention()),
        _model("attention", 2024, "ModernBERT", "modernbert", "ModernBertForMaskedLM", _paper("2412.13663")),
    ), key=lambda item: item.year),
    _part("rl", 1992, "Q-learning target", "rl:td_target", "https://doi.org/10.1007/BF00992698"),
    _part("rl", 1994, "SARSA target", "rl:td_target", "http://incompleteideas.net/book/the-book-2nd.html"),
    _part("rl", 2013, "DQN", "rl:dqn_loss", _paper("1312.5602")),
    _part("rl", 2015, "Double DQN", "rl:dqn_loss", _paper("1509.06461")),
    _part("rl", 2015, "Dueling", "rl:DiscreteQNetwork", _paper("1511.06581")),
    _part("rl", 2015, "TRPO", "rl:trpo_step", _paper("1502.05477")),
    _part("rl", 2015, "DDPG", "rl:ControlTrainer", _paper("1509.02971")),
    _part("rl", 2017, "C51", "rl:project_atoms", _paper("1707.06887")),
    _part("rl", 2017, "PPO", "rl:PPOTrainer", _paper("1707.06347")),
    _part("rl", 2018, "V-trace", "rl:vtrace", _paper("1802.01561")),
    _part("rl", 2018, "SAC", "rl:ControlTrainer", _paper("1801.01290")),
    _model("rl", 2023, "DreamerV3", "dreamer", "DreamerModel", _paper("2301.04104")),
    _part("rl", 2023, "DPO", "rl:preference_loss", _paper("2305.18290")),
    _part("rl", 2023, "On-policy distillation", "rl:OPDTrainer", _paper("2306.13649")),
    _part("rl", 2024, "GRPO", "rl:GRPOTrainer", _paper("2402.03300")),
    _part("rl", 2024, "DPPO denoising surrogate", "rl:dppo_loss", _paper("2409.00588")),
    _part("rl", 2025, "DVPO", "rl:dvpo_policy_loss", _paper("2502.16944")),
    _part("rl", 2025, "Search-R1 observation masking", "rl:AgentGRPOTrainer", _paper("2503.09516")),
    _part("rl", 2025, "DAPO", "rl:GRPOTrainer", _paper("2503.14476")),
    _part("rl", 2025, "VAPO advantage targets", "rl:reasoning_targets", _paper("2504.05118")),
    _part("rl", 2025, "Truncated PPO targets", "rl:reasoning_targets", _paper("2506.15050")),
    _part("rl", 2025, "GSPO", "rl:gspo_loss", _paper("2507.18071")),
    _part("rl", 2025, "ARPO shared credit", "rl:arpo_shared_credit", _paper("2507.19849")),
    _part("rl", 2025, "GMPO", "rl:grouped_policy_loss", _paper("2507.20673")),
    _part("rl", 2025, "GFPO", "rl:gfpo_indices", _paper("2508.09726")),
    _part("rl", 2025, "Diffusion DGPO", "rl:diffusion_dgpo_loss", _paper("2510.08425")),
    _part("rl", 2026, "DIPOLE", "rl:dipole_loss", _paper("2601.00898")),
    _part("rl", 2026, "GDPO", "rl:gdpo_advantages", _paper("2601.05242")),
    _part("rl", 2026, "OPSD", "rl:OPSDTrainer", _paper("2601.18734")),
    _part("rl", 2026, "STAPO", "rl:stapo_mask", _paper("2602.15620")),
    _part("rl", 2026, "Bilateral DGPO", "rl:grouped_policy_loss", _paper("2603.14389")),
    _part("rl", 2026, "Distribution-guided DGPO", "rl:distribution_guidance", _paper("2605.03327v1")),
    _part("rl", 2026, "vOPD", "rl:distillation_loss", _paper("2605.07865")),
    _part("rl", 2026, "RLDT particle objective", "rl:density_transport_loss", _paper("2606.08602")),
    _part("rl", 2026, "Beta OPSD", "rl:distillation_loss", _paper("2607.28582")),
    _part("rl", 2026, "SDPO", "rl:SDPOTrainer", _paper("2601.20802")),
    _part("rl", 2026, "EOPD", "rl:EOPDTrainer", _paper("2603.07079")),
    _part("rl", 2026, "TAPO", "rl:tapo_loss", _paper("2610.13020")),
    _part("rl", 2026, "VESPO weights", "rl:vespo_weights", _paper("2602.10693")),
    _part("diffusion", 2019, "Denoising score matching", "components.diffusion:score_matching_loss",
          _paper("1907.05600")),
    _part("diffusion", 2019, "Annealed Langevin", "components.diffusion:annealed_langevin", _paper("1907.05600")),
    _part("diffusion", 2020, "DDPM", "components.diffusion:GaussianDiffusion", _paper("2006.11239")),
    _part("diffusion", 2020, "DDIM", "components.diffusion:GaussianDiffusion", _paper("2010.02502")),
    _part("diffusion", 2022, "EDM", "components.diffusion:edm_sample", _paper("2206.00364")),
    _part("diffusion", 2022, "Rectified Flow", "components.diffusion:RectifiedFlow", _paper("2209.03003")),
    _model("diffusion", 2022, "DiT", "dit", "DiTForImageGeneration", _paper("2212.09748")),
    _model("diffusion", 2025, "LLaDA", "llada", "LLaDAForMaskedLM", _paper("2502.09992")),
    _model("diffusion", 2025, "BD3-LM", "bd3lm", "BD3LMForMaskedLM", _paper("2503.09573")),
    _part("diffusion", 2025, "MeanFlow", "components.diffusion:meanflow_loss", _paper("2505.13447")),
    _model("diffusion", 2025, "JiT", "jit", "JiTForImageGeneration", _paper("2511.13720")),
    _part("diffusion", 2025, "Improved MeanFlow", "components.diffusion:meanflow_loss", _paper("2512.02012")),
    _part("kernels", 2019, "RMSNorm", "kernels:residual_rms_norm", _paper("1910.07467")),
    _part("kernels", 2020, "Gated activations", "kernels:gated_activation", _paper("2002.05202")),
    _part("kernels", 2021, "Rotary pairs", "kernels:rotary_pairs", _paper("2104.09864")),
    _part("kernels", 2023, "GQA", "kernels:grouped_causal_attention", _paper("2305.13245")),
    _part("kernels", 2023, "Paged KV", "kernels:paged_causal_attention", _paper("2309.06180")),
    _part("kernels", 2024, "Delta recurrence", "kernels:cuda_delta_scan", _paper("2412.06464")),
    _part("optim", 1951, "Stochastic approximation / SGD", "optim:SGD", "https://doi.org/10.1214/aoms/1177729586"),
    _part("optim", 2011, "AdaGrad", "optim:Adagrad", "https://jmlr.org/papers/v12/duchi11a.html"),
    _part("optim", 2012, "AdaDelta", "optim:Adadelta", _paper("1212.5701")),
    _part("optim", 2012, "RMSprop", "optim:RMSprop", "https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf"),
    _part("optim", 2014, "Adam", "optim:Adam", _paper("1412.6980")),
    _part("optim", 2014, "AdaMax", "optim:Adamax", _paper("1412.6980")),
    _part("optim", 2016, "NAdam", "optim:NAdam", "https://docs.pytorch.org/docs/stable/generated/torch.optim.NAdam.html"),
    _part("optim", 2017, "AdamW", "optim:AdamW", _paper("1711.05101")),
    _part("optim", 2018, "Adafactor", "optim:Adafactor", _paper("1804.04235")),
    _part("optim", 2018, "Shampoo", "optim:Shampoo", _paper("1802.09568")),
    _part("optim", 2018, "Yogi", "optim:Yogi",
          "https://proceedings.neurips.cc/paper/2018/hash/90365351ccc7437a1309dc64e4db32a3-Abstract.html"),
    _part("optim", 2019, "LAMB", "optim:LAMB", _paper("1904.00962")),
    _part("optim", 2019, "RAdam", "optim:RAdam", _paper("1908.03265")),
    _part("optim", 2020, "AdaBelief", "optim:AdaBelief", _paper("2010.07468")),
    _part("optim", 2023, "Lion", "optim:Lion", _paper("2302.06675")),
    _part("optim", 2024, "Muon", "optim:Muon", "https://github.com/KellerJordan/Muon"),
    _part("optim", 2024, "Cautious AdamW", "optim:CautiousAdamW", _paper("2411.16085")),
    _part("optim", 2025, "NorMuon", "optim:NorMuon", _paper("2510.05491")),
)

SERIES = tuple(dict.fromkeys(entry.series for entry in _INDEX))


def list_lineage(series: str | None = None) -> tuple[Milestone, ...]:
    """Return a chronological subset, without initializing models or clients."""
    if series is None:
        return _INDEX
    if series not in SERIES:
        raise ValueError(f"Unknown series {series!r}. Choose from {', '.join(SERIES)}")
    return tuple(entry for entry in _INDEX if entry.series == series)
