"""Source layout for model collections, standalone algorithms and evaluators.

The strings on the left are part of the public import contract for old
checkpoints. New code should import the package containing the implementation.
"""

# Old package boundaries remain usable as exact catalog filters. A diffusion
# type can now live with other models that consume the same input modality.
LEGACY_DOMAINS = {
    "language": (
        "bert", "coai", "deepseek_v3", "gemma", "gemma2", "gemma3", "glm_loop", "glm4",
        "gpt_oss", "gpt1", "gpt2", "gpt3", "hrm_text", "huginn", "kimi_k2", "llama", "llama4",
        "minimax_m2", "mistral", "mixtral", "modernbert", "ouro", "qwen2", "qwen3", "qwen3_5",
        "qwen3_5_moe", "qwen3_moe", "t5",
    ),
    "vision_language": (
        "gemma3_vl", "idefics3", "internvl", "llama4_vl", "llava", "llava_next", "llava_next_video",
        "loopvl", "ministral3", "mistral3", "mllama", "paligemma", "qwen2_5_vl", "qwen3_5_moe_vl",
        "qwen3_5_vl", "qwen3_vl", "smolvlm",
    ),
    "computer_vision": ("moonvit", "resnet", "vit"),
    "sequence_modeling": ("encoder", "jamba", "mamba2"),
    "diffusion_models": ("bd3lm", "dit", "jit", "llada"),
    "audio_language": ("moshi",),
    "video_generation": ("wan",),
    "self_supervised": ("ijepa", "lejepa", "pjepa", "vjepa", "vjepa21"),
    "multimodal_learning": ("mjepa", "vljepa"),
    "world_models": ("dreamer", "hjepa", "lewam", "lewm"),
}

OP_GROUPS = {
    "attn": ("attention", "delta", "mla", "paged_extend", "paged_scatter", "paged_step", "shared_decode"),
    "norm": ("normalization", "layer_norm"),
    "moe": ("routed_swiglu",),
    "quant": ("mxfp4",),
    "loss": ("linear_ce", "sigreg"),
    "train": ("training",),
}

HARNESS_GROUPS = {
    "lm": ("long_context", "huginn", "expert_decode", "loop_training", "responses", "denoising_benchmark"),
    "vlm": (
        "anyres", "anyres_budget", "anyres_queries", "cross_benchmark", "hybrid_edits", "hybrid_multimodal",
        "hybrid_pressure", "hybrid_sharing", "hybrid_workload", "image_batching", "image_edits", "image_planning",
        "image_reuse", "image_snapshots", "image_spans", "llava_batches", "llava_repack", "multimodal",
        "multimodal_benchmark", "patch_positions", "prepared_images", "qwen_batches", "recurrent_depth",
        "video_groups", "video_prefix", "vision_budget", "vision_suffix", "visual_context",
    ),
    "attn": ("attention_benchmark", "attention_precision", "mla_benchmark"),
    "kv": (
        "branch_benchmark", "branch_decode", "branch_pages", "continuous", "host_planning", "hybrid_benchmark",
        "packed_suffix", "page_profile", "paged_continuous", "paged_suffix", "precision_replay", "prefill",
        "prefill_benchmark", "prefill_inputs", "prefill_plan", "prefix_benchmark", "prefix_planning",
        "prefix_pressure", "prefix_profile", "prefix_streams", "retained", "session_pressure", "shared_pages",
        "shared_prefill", "split_decode",
    ),
    "ops": (
        "distillation_benchmark", "loss_benchmark", "muon_benchmark", "router_benchmark",
        "sigreg_benchmark", "training_benchmark",
    ),
    "stream": ("duplex", "live", "stream_adapters"),
}
