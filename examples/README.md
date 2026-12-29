# CoAI examples

[🌌 CoAI](../README.md) · [🗂 Model domains](../docs/modeling.md#implementation-map) · [🧬 Algorithm series](../docs/lineages.md)

Install the checkout with `python -m pip install -e .` and run a script from
the repository root, for example `python examples/auto_models.py`. Start
with the small CPU examples. Use `.[weights]` for SafeTensors. The
[⚙️ runtime guide](../docs/accelerated.md) covers optional CUDA and
multi-process requirements.

## Streaming, model internals and video

| Experiment | Script |
| --- | --- |
| Interrupt a caption and discard obsolete screen updates | [🎙️ skydive.py](skydive.py) |
| Update a visual connector with frozen language and vision towers | [🖼️ recipe_smolvlm.py](recipe_smolvlm.py) |
| Accumulate image and video answers, train the draft head and restart | [🧠 recipe_moe_video.py](recipe_moe_video.py) |
| Compare CLIP image prefixes and text-only decoding | [🖼️ llava.py](llava.py) |
| Pack AnyRes detail tiles, train and edit a second image | [🔍 llava_next.py](llava_next.py) |
| Limit CLIP views and reuse unchanged crops after a local edit | [🧩 anyres_budget.py](anyres_budget.py) |
| Check text-query tiling across an image edit and full KV restoration | [🔎 anyres_queries.py](anyres_queries.py) |
| Plan KV overlap, fork video answers, resume paused rows and replay an edit | [🎬 llava_batches.py](llava_batches.py) · [📦 Memory guide](../docs/llava_repack.md) |
| Retain Qwen2.5-VL and Qwen3-VL clips, edit time, pause text and fork answers | [🎞️ qwen_batches.py](qwen_batches.py) · [📊 Replay guide](../docs/qwen_batches.md) |
| Branch an answer after its shared prefix is evicted and compare four policies | [🌿 prefix_pressure.py](prefix_pressure.py) · [🧮 Measurements](../docs/prefix_pressure.md) |
| Size dense and MoE Qwen3.5 caches, change timestamps and branch after eviction | [🧠 hybrid_pressure.py](hybrid_pressure.py) · [🎞️ Measurements](../docs/hybrid_pressure.md) |
| Keep video and text endpoints across a burst of edits | [⏱️ bounded_replay.py](bounded_replay.py) · [📊 Replay and copy costs](../docs/bounded_replay.md) |
| Share attention storage across video answers and decode after clearing it | [🎞️ hybrid_sharing.py](hybrid_sharing.py) · [📊 Footprint and latency](../docs/hybrid_sharing.md) |
| Mix stills and pooled clips in a single text decoder | [📽️ llava_next_video.py](llava_next_video.py) |
| Does an interrupted video stream evict another session's prefix? | [🧭 session_pressure.py](session_pressure.py) |
| Can an edited image reuse projections after a change in padding? | [🖼️ image_edits.py](image_edits.py) |
| Hand a visual prefix to independent consumers and score text answers | [🔀 prefix_streams.py](prefix_streams.py) |
| Schedule variable-length image prompts and continue text from compact KV | [📥 prefill.py](prefill.py) |
| Interrupt a visual answer, reclaim its slot and replay the prompt | [🔄 continuous.py](continuous.py) |
| Compare direct page reads and packed KV on image prompt replay | [🧩 paged_continuous.py](paged_continuous.py) |
| Share an image prompt across independent readers and cancel the first one | [🗂️ shared_pages.py](shared_pages.py) |
| Batch different images and reuse a duplicate during generation | [🖼️ shared_prefill.py](shared_prefill.py) |
| Edit a question and append an image with direct KV page reads | [📖 paged_suffix.py](paged_suffix.py) |
| Pack unequal edits and deduplicate concurrent readers | [⚡ packed_suffix.py](packed_suffix.py) |
| Share image projections across two waves of questions | [🖼️ vision_suffix.py](vision_suffix.py) |
| Compare CPU and device planning for an album | [🧭 host_planning.py](host_planning.py) |
| Reuse a processed image across questions | [🖼️ prepared_images.py](prepared_images.py) |
| Swap images and inspect projection hits and KV reuse | [🧩 image_spans.py](image_spans.py) |
| Plan portrait and landscape questions under a tight queue limit | [🖼️ image_planning.py](image_planning.py) |
| Split a ragged prefill by input bytes and patches | [🧮 vision_budget.py](vision_budget.py) |
| Check CUDA allocation growth with fixed image-prefix workers | [🔁 prefix_workers.py](prefix_workers.py) |
| Resume image and text training with a frozen Llama 4 backbone | [🧩 recipe_llama4.py](recipe_llama4.py) |
| Reuse multi-image prefixes and verify candidate scores | [🦙 llama4.py](llama4.py) |
| Train on a local still and resume on a timestamped clip | [🎞️ recipe_visual_data.py](recipe_visual_data.py) |
| Sample timed frames for SmolVLM2 | [🎞️ smolvlm_video.py](smolvlm_video.py) |
| Replay edited and sliding clips, auditing per-layer KV | [🎬 video_prefix.py](video_prefix.py) |
| Compare visual position rules on fixed answer histories | [📐 patch_positions.py](patch_positions.py) |
| Run offline text training and resume an update | [🧪 Training recipes](../docs/recipes.md) |
| Compare cached BF16 decisions with selective FP32 replay | [🔬 precision_replay.py](precision_replay.py) |
| Run SmolVLM with local visual prompts | [🖼️ smolvlm.py](smolvlm.py) |
| Process image tiles with InternVL | [🧩 internvl.py](internvl.py) |
| Inspect Pixtral vision and a Mistral text decoder | [📷 mistral3.py](mistral3.py) |
| Train and branch a YaRN image-text decoder | [🌄 ministral3.py](ministral3.py) |
| Train and sample a small Wan2.1 video model | [🎞️ wan.py](wan.py) |
| Trace sparse attention across GLM loop visits | [🔁 glm_loop.py](glm_loop.py) |
| Exercise expert routing in MiniMax-M2 | [🧠 minimax_m2.py](minimax_m2.py) |
| Intervene on sparse features inside GPT-oss | [🔍 interpretability.py](interpretability.py) |

## Models and checkpoints

| Experiment | Script |
| --- | --- |
| How do I train and reload Qwen2, Qwen3, Qwen3.5 dense and MoE text, GLM-4, DeepSeek-V3 and Kimi K2? | [📝 chinese_decoders.py](chinese_decoders.py) |
| Can I check a public Qwen index before downloading weights or extract just the text model offline? | [📦 qwen_text_checkpoint.py](qwen_text_checkpoint.py) |
| How do I compare H-JEPA predictor contexts after multi-step training? | [🧭 hjepa_context.py](hjepa_context.py) |
| How do I verify an independent draft decoder against a target? | [🔍 speculative_decoding.py](speculative_decoding.py) |
| How do I train LeWM and refine a LeWAM action plan? | [🧭 world_action.py](world_action.py) |
| How much memory does the vocabulary projection use during training? | [📏 benchmark_linear_loss.py](benchmark_linear_loss.py) |
| Which backbone or task head does a configuration create? | [🧩 auto_models.py](auto_models.py) |
| How do I exchange sharded model weights? | [🧰 checkpoint_families.py](checkpoint_families.py) |
| How do recurrent decoding and masked diffusion differ? | [🔍 architecture_collection.py](architecture_collection.py) |
| How do I train GPT-2, BERT and T5 on token IDs? | [📚 text_families.py](text_families.py) |
| How do I inspect attention and reuse a prefix across two requests? | [🔍 gpt2_family.py](gpt2_family.py) |
| How do I train LLaDA and BD3-LM without projecting every token? | [🎭 masked_diffusion.py](masked_diffusion.py) |
| How do I compare MLA activation and weight gradients on CUDA with expanded FP64 keys and values? | [🧮 mla_backward.py](mla_backward.py) |
| How do I branch a compressed MLA prompt and check both continuations? | [🗜️ mla_cache.py](mla_cache.py) |
| How do I update Kimi K2 projections with Gram Newton-Schulz and resume training? | [🧮 gram_muon.py](gram_muon.py) |
| How do I train a hybrid language model? | [🌐 hybrid_lm.py](hybrid_lm.py) |
| How do I train a sparse stack and attach video features? | [🎞️ frontier_models.py](frontier_models.py) |

## Vision, multimodal learning and world models

| Experiment | Script |
| --- | --- |
| How do I train video and latent dynamics models? | [📹 vjepa.py](vjepa.py) · [🌙 dreamer.py](dreamer.py) |
| How do I train on interleaved media, generate text and verify shared prefix KV? | [📷 qwen3_vl.py](qwen3_vl.py) |
| How do I train Qwen3.5 on images, videos and text, then reuse a prompt? | [🎬 qwen3_5_vl.py](qwen3_5_vl.py) |
| Can I pause and fork a video request without losing recurrent state? | [🔎 hybrid_multimodal.py](hybrid_multimodal.py) |
| How do I check sparse routing, draft loss and cached generation for Qwen3.5 MoE? | [🧠 qwen3_5_moe_vl.py](qwen3_5_moe_vl.py) |
| When does a recurrent snapshot pay off across repeated questions? | [⏱️ hybrid_cache.py](hybrid_cache.py) |
| How do I train Llama 3.2 visual gates and reuse projected image KV? | [🖼️ mllama.py](mllama.py) |
| How do I change image groups without rebuilding every visual projection? | [🖼️ mllama_image_reuse.py](mllama_image_reuse.py) · [📊 Timing and memory](../docs/mllama_image_reuse.md) |
| Can I drop old image groups before decoding text? | [🖼️ mllama_decode.py](mllama_decode.py) · [📊 Continuation benchmarks](../docs/mllama_decode.md) |
| How do I share partially overlapping image sets? | [🖼️ mllama_index.py](mllama_index.py) · [📊 Indexed attention](../docs/mllama_index.md) |
| Can several questions share visual KV across batch rows? | [🖼️ mllama_shared_rows.py](mllama_shared_rows.py) · [📊 Storage accounting](../docs/mllama_image_reuse.md#share-projected-kv-across-rows) |
| Can I reuse CPU tiles after evicting device KV? | [🖼️ mllama_snapshots.py](mllama_snapshots.py) · [📚 Registration](../docs/mllama_image_reuse.md#register-images-once) |
| How do I train a Qwen3 MoE decoder and inspect routed assignments? | [🧩 qwen3_moe.py](qwen3_moe.py) |
| Do segment scores and KV growth agree across dense, sparse and hybrid decoders? | [📊 long_context.py](long_context.py) |
| What does activation checkpointing save on the full decoder? | [🔬 loop_training.py](loop_training.py) |
| How can I replay the same latent noise at different depths? | [🔁 huginn.py](huginn.py) |
| How do I fit exit gates on a shared Transformer stack? | [🔀 ouro.py](ouro.py) |
| How do I predict speech while listening to another stream? | [🎧 moshi.py](moshi.py) |
| How do CUDA score tiles affect training memory and gradients? | [⚙️ linear_ce.py](linear_ce.py) |
| What is the KV cost of shared Transformer blocks? | [🔁 hrm_text.py](hrm_text.py) |
| Can I reuse unchanged parts of a video and train on feedback? | [🧩 qwen2_5_vl_cache.py](qwen2_5_vl_cache.py) |
| How do I train and decode video using elapsed time in Qwen2.5-VL? | [🎞️ qwen2_5_vl.py](qwen2_5_vl.py) |
| How can I reuse Idefics3 image features across requests? | [🔁 idefics3_prefix.py](idefics3_prefix.py) |
| How do I keep shared KV across steps and stop each answer independently? | [🌱 branch_decode.py](branch_decode.py) |
| Can I prune a video answer and recover an earlier KV snapshot? | [📄 paged_branches.py](paged_branches.py) |
| How do I keep PrefixLM boundaries when two answers share private pages? | [📷 paligemma_branches.py](paligemma_branches.py) |
| How can I resume just one of many causal answers? | [🌿 branches.py](branches.py) |
| How do I train and decode interleaved images with Idefics3? | [🖼️ idefics3.py](idefics3.py) |
| When can a changed prompt reuse image KV? | [🪟 gemma3.py](gemma3.py) |
| Can two questions reuse one image without leaking text? | [🖼️ loopvl.py](loopvl.py) |
| How do I plan from latent goals and replan on new features? | [🎯 vjepa2_ac_planning.py](vjepa2_ac_planning.py) |
| How do actions affect future frame features? | [🤖 vjepa2_ac.py](vjepa2_ac.py) |
| How can piano controls predict the next audio segment? | [🎹 music_jepa.py](music_jepa.py) |
| Can a temporary instruction teach shorter answers? | [✂️ privileged_distillation.py](privileged_distillation.py) |
| How can verifier feedback train a text policy? | [📝 sdpo.py](sdpo.py) |
| How does the student replay an image-conditioned answer? | [🎞️ multimodal_sdpo.py](multimodal_sdpo.py) |
| How does teacher entropy change a distillation update? | [🎓 advanced_opd.py](advanced_opd.py) |
| How do prefix likelihoods affect a policy update? | [🧭 advanced_policy.py](advanced_policy.py) |
| Can I combine full prefix hits, short follow-ups and new image requests? | [🧩 aya_suffix.py](aya_suffix.py) · [📊 GPU replay](../docs/aya_suffix.md) |
| How do I append a new image, branch text answers and reload an Aya Vision checkpoint? | [🖼️ aya_vision.py](aya_vision.py) · [📚 Cohere decoders](../docs/aya_vision.md) |
| How does bidirectional prompt attention affect image and KV reuse in PaliGemma 1 and 2? | [🔍 paligemma.py](paligemma.py) |
| How do I train a GPT story classifier and probe a JEPA teacher? | [🎥 gpt_jepa.py](gpt_jepa.py) |
| How do I resume an I-JEPA or V-JEPA training run? | [🎥 train_reference_jepa.py](train_reference_jepa.py) |
| How do I train LLM-JEPA and evaluate a hierarchical world model? | [🧬 model_lineages.py](model_lineages.py) |
| How do I run multimodal prediction, diffusion, OPD and OPSD? | [🔬 research_updates.py](research_updates.py) |
| How can I run OPD or OPSD without materializing both full response-logit tensors? | [🎓 tiled_distillation.py](tiled_distillation.py) |

## Attention, experts and generation

| Experiment | Script |
| --- | --- |
| How do masks, incremental decoding and depth loops differ? | [🔭 attention_paths.py](attention_paths.py) |
| How do I train and check seven attention schedules? | [🔬 attention_families.py](attention_families.py) |
| Does cached decoding agree with full causal attention? | [📐 compare_attention.py](compare_attention.py) |
| How much state do four different mixers retain after 37 tokens? | [🌠 mixer_families.py](mixer_families.py) |
| How can two predictions guide a single action? | [📦 connected_tasks.py](connected_tasks.py) |
| Which caches grow with the prefix? | [📏 streaming_decoder.py](streaming_decoder.py) |
| Can two requests branch from the same partial KV page? | [📄 paged_decode.py](paged_decode.py) |
| How does load correction affect router utilization? | [⚖️ train_moe.py](train_moe.py) |

## Reinforcement learning and evaluation

| Experiment | Script |
| --- | --- |
| How are prompt rewards converted into policy updates? | [🎯 train_policy.py](train_policy.py) |
| How do I clip whole responses or bootstrap truncated trajectories? | [🎲 sequence_policy.py](sequence_policy.py) |
| How can I compare group policy updates and preference losses? | [🎯 policy_objectives.py](policy_objectives.py) |
| How do I train preference adapters on an INT4 base? | [🪶 preference_tuning.py](preference_tuning.py) |
| Can I reproduce an evaluation from separate partitions? | [🔬 evaluate_shards.py](evaluate_shards.py) |
| How do I update a Qwen policy from assistant and local tool turns? | [🛠️ agent_grpo.py](agent_grpo.py) |
| What happens when a requested tool is not authorized? | [🛡️ agent_harness.py](agent_harness.py) |

## Training systems and kernels

| Experiment | Script |
| --- | --- |
| How do I exercise training, kernels and inference together? | [⚙️ algorithm_systems.py](algorithm_systems.py) |
| How much error do AWQ, GPTQ and FP8 introduce? | [📊 calibration.py](calibration.py) |
| Can I check fused residual RMSNorm separately? | [🛠️ fused_norm.py](fused_norm.py) |
| Do two CPU expert shards match an unsharded model? | [🔬 expert_parallel.py](expert_parallel.py) |
| How do tensor, context, pipeline and optimizer partitions compare? | [🖧 distributed_training.py](distributed_training.py) |

Use the [📋 harness guide](../docs/harness.md) to run the bundled
[📝 tokenized cases](suite.jsonl) or [🔁 rolling cases](rolling_suite.jsonl).
The scripts use synthetic data by default. A successful run checks execution
and numerical behavior. Model quality requires representative data and weights.
