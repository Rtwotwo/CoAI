# Reading and modifying a CoAI model

[🏠 CoAI](../README.md) · [🧭 Task factories](architecture.md) · [🧰 Checkpoints](checkpoint_families.md) · [🧪 GPT-2 example](../examples/gpt2_family.py)

## Trace one GPT-2 call

Start in [modeling_gpt2.py](../src/coai/models/language/gpt2/modeling_gpt2.py).
The factory chooses a class from the configuration. Once the class is
constructed, the forward pass runs PyTorch modules defined in that file.
Transformers is an optional dependency for reference tests.

1. `GPT2Model` validates token IDs or input embeddings, sums learned token,
   position and optional type embeddings, and prepares key visibility.
2. `GPT2Block` normalizes the residual stream before each sublayer.
   `GPT2Conv1D` stores projection matrices in input-by-output order.
3. `GPT2Attention` projects and splits heads, extends the self-attention
   history and applies the causal mask. Optional cross-attention uses
   separate queries and reads encoder memory with its own visibility mask.
4. `GPT2MLP` expands the channel width, applies the configured nonlinearity
   and projects back to the residual width.
5. `GPT2ForCausalLM` projects normalized features into vocabulary logits.
   `loss` shifts targets by one position. `inspect` exposes intermediate
   tensors. Sequence, token, span and multiple-choice heads reuse the backbone.

The following CPU check compares a shared prefix against a complete pass.

```python
import torch
from coai import AutoModelForCausalLM, GPT2Config

config = GPT2Config(
    vocab_size=97, dim=32, heads=4, layers=2, hidden_dim=64,
    max_positions=64, attention_backend="sdpa",
)
model = AutoModelForCausalLM.from_config(config)
ids = torch.randint(0, 97, (2, 13))
model.loss(ids).backward()
model.eval()
with torch.no_grad():
    full = model(ids)
    scores, prefix = model.prefill(ids[:, :9], chunk_size=4)
    suffix, extended = model.decode(ids[:, 9:], prefix)
    torch.testing.assert_close(scores, full[:, 8])
    torch.testing.assert_close(suffix, full[:, 9:])
    assert (prefix.length, extended.length) == (9, 13)
```

For padded GPT-2 prompts, pass a binary `attention_mask` to `prefill`.
The returned scores correspond to the last visible token per row. The cache
contains every physical position. On the next call to `decode`, supply the
full extended mask and position IDs for the new tokens. Keep the same
encoder memory when conditioning on an external source. Rebuild snapshots
after changing the model parameters, dtype or device.

The [training example](../examples/gpt2_family.py) also enables activation
checkpointing, verifies attention probabilities, branches a request, saves
and reloads a checkpoint, and transfers the backbone to question answering.

## Implementation map

For cross-domain collections, see [JEPA](../src/coai/models/jepa/README.md),
[GPT](lineages.md#gpt-implementations-and-evaluation) and
[Chinese LLMs](lineages.md#chinese-language-model-families).
[Attention](../src/coai/nn/attention/README.md) has its own operator registry.

Browse by primary domain. Each implementation links to executable PyTorch
code, each configuration links to its constructor, and the model type is the
identifier accepted by `AutoConfig.for_model`. Use `coai-models --json` for
required arguments, input modalities, import paths and available task heads.

The [registry](../src/coai/models/auto) supplies this index. After changing a
family summary or registering a model, run `python tools/update_model_index.py`.

<!-- BEGIN MODEL INDEX -->

### Audio language

Models that combine speech tokens and text for spoken interaction. Filter with `coai-models --domain audio_language`.

| Implementation | Model type | Configuration | Core methods |
| --- | --- | --- |
| [Moshi](../src/coai/models/audio_language/moshi/modeling_moshi.py) | `moshi` | [`MoshiConfig`](../src/coai/models/audio_language/moshi/configuration_moshi.py) | A temporal transformer listens to both speakers and predicts text. A causal depth decoder then generates the model's speech one codebook at a time. |

### Computer vision

Image classifiers, patch encoders and visual backbones for images and video. Filter with `coai-models --domain computer_vision`.

| Implementation | Model type | Configuration | Core methods |
| --- | --- | --- |
| [MoonViT](../src/coai/models/computer_vision/moonvit/modeling_moonvit.py) | `coai_moonvit` | [`MoonViTConfig`](../src/coai/models/computer_vision/moonvit/configuration_moonvit.py) | Axial rotary embeddings and temporal pooling turn variable-resolution frames into visual prefixes. |
| [ResNet](../src/coai/models/computer_vision/resnet/modeling_resnet.py) | `coai_resnet` | [`ResNetConfig`](../src/coai/models/computer_vision/resnet/configuration_resnet.py) | Residual stages and bottlenecks expose feature maps and an image classifier. |
| [ViT](../src/coai/models/computer_vision/vit/modeling_vit.py) | `coai_vit` | [`ViTConfig`](../src/coai/models/computer_vision/vit/configuration_vit.py) | Patch embeddings and interpolated spatial positions support image features and classification. |

### Diffusion and flow

Discrete text diffusion, image denoising and continuous flow models. Filter with `coai-models --domain diffusion_models`.

| Implementation | Model type | Configuration | Core methods |
| --- | --- | --- |
| [BD3-LM](../src/coai/models/diffusion_models/bd3lm/modeling_bd3lm.py) | `coai_bd3lm` | [`BD3LMConfig`](../src/coai/models/diffusion_models/bd3lm/configuration_bd3lm.py) | Denoise blocks of text with paired clean and noisy inputs and reuse a clean prefix. |
| [DiT](../src/coai/models/diffusion_models/dit/modeling_dit.py) | `coai_dit` | [`DiTConfig`](../src/coai/models/diffusion_models/dit/configuration_dit.py) | Adaptive normalization conditions image denoising and flow prediction with classifier-free guidance. |
| [JiT](../src/coai/models/diffusion_models/jit/modeling_jit.py) | `coai_jit` | [`JiTConfig`](../src/coai/models/diffusion_models/jit/configuration_jit.py) | Predict clean pixels, derive velocities and learn interval-dependent flows. |
| [LLaDA](../src/coai/models/diffusion_models/llada/modeling_llada.py) | `coai_llada` | [`LLaDAConfig`](../src/coai/models/diffusion_models/llada/configuration_llada.py) | Fill masked text spans through iterative, confidence-ranked token refinement. |

### JEPA and latent world models

Image, video, multimodal and action-conditioned predictors, with Dreamer as an RSSM comparison. Filter with `coai-models --domain jepa`.

| Implementation | Model type | Configuration | Core methods |
| --- | --- | --- |
| [Dreamer](../src/coai/models/jepa/dreamer/modeling_dreamer.py) | `coai_dreamer` | [`DreamerConfig`](../src/coai/models/jepa/dreamer/configuration_dreamer.py) | Learn categorical latent dynamics and train a policy on imagined trajectories. |
| [H-JEPA](../src/coai/models/jepa/hjepa/modeling_hjepa.py) | `coai_hjepa` | [`HJEPAConfig`](../src/coai/models/jepa/hjepa/configuration_hjepa.py) | Predict states over multiple timescales and plan actions through a temporal hierarchy. |
| [I-JEPA](../src/coai/models/jepa/ijepa/modeling_ijepa.py) | `coai_ijepa` | [`IJepaConfig`](../src/coai/models/jepa/ijepa/configuration_ijepa.py) | Predict several masked image regions from one context using an exponential moving average teacher. |
| [LeJEPA](../src/coai/models/jepa/lejepa/modeling_lejepa.py) | `coai_lejepa` | [`LeJEPAConfig`](../src/coai/models/jepa/lejepa/configuration_lejepa.py) | Align multiple views with a shared encoder and sliced Gaussian regularization. |
| [LeWAM](../src/coai/models/jepa/lewam/modeling_lewam.py) | `coai_lewam` | [`LeWAMConfig`](../src/coai/models/jepa/lewam/configuration_lewam.py) | Learn latent dynamics and a goal-conditioned action flow, then refine sampled trajectories. |
| [LeWorldModel (LeWM)](../src/coai/models/jepa/lewm/modeling_lewm.py) | `coai_lewm` | [`LeWMConfig`](../src/coai/models/jepa/lewm/configuration_lewm.py) | Predict future ViT embeddings with action-conditioned causal blocks and SIGReg. |
| [MJEPA](../src/coai/models/jepa/mjepa/modeling_mjepa.py) | `coai_mjepa` | [`MJEPAConfig`](../src/coai/models/jepa/mjepa/configuration_mjepa.py) | Learn joint audio and video embeddings through nine masked prediction objectives. |
| [Music-JEPA](../src/coai/models/jepa/music_jepa/modeling_music_jepa.py) | `coai_music_jepa` | [`MusicJEPAConfig`](../src/coai/models/jepa/music_jepa/configuration_music_jepa.py) | Predict sound from aligned piano actions and spectrograms with independent encoders and a moving-average teacher. |
| [P-JEPA](../src/coai/models/jepa/pjepa/modeling_pjepa.py) | `coai_pjepa` | [`PJEPAConfig`](../src/coai/models/jepa/pjepa/configuration_pjepa.py) | Use clip-causal attention and action pooling to learn representations of procedural video. |
| [V-JEPA](../src/coai/models/jepa/vjepa/modeling_vjepa.py) | `coai_vjepa` | [`VJEPAConfig`](../src/coai/models/jepa/vjepa/configuration_vjepa.py) | Predict masked video tubelets with a momentum teacher and multi-scale target masks. |
| [V-JEPA 2.1](../src/coai/models/jepa/vjepa21/modeling_vjepa21.py) | `coai_vjepa21` | [`VJEPA21Config`](../src/coai/models/jepa/vjepa21/configuration_vjepa21.py) | Supervise dense image and video predictions at several encoder depths. |
| [V-JEPA 2-AC](../src/coai/models/jepa/vjepa2_ac/modeling_vjepa2_ac.py) | `coai_vjepa2_ac` | [`VJEPA2ACConfig`](../src/coai/models/jepa/vjepa2_ac/configuration_vjepa2_ac.py) | Predict future video patches from frozen frame features, robot states and actions. |
| [VL-JEPA](../src/coai/models/jepa/vljepa/modeling_vljepa.py) | `coai_vljepa` | [`VLJEPAConfig`](../src/coai/models/jepa/vljepa/configuration_vljepa.py) | Retrieve text embeddings from image or video features and detect changes across frames. |

### Language

Autoregressive decoders, bidirectional text encoders and text-to-text models. Filter with `coai-models --domain language`.

| Implementation | Model type | Configuration | Core methods |
| --- | --- | --- |
| [BERT](../src/coai/models/language/bert/modeling_bert.py) | `coai_bert` | [`BertConfig`](../src/coai/models/language/bert/configuration_bert.py) | Bidirectional attention supports masked tokens, sentence pairs, classification and span extraction. |
| [CoAI decoder](../src/coai/models/language/coai/modeling_coai.py) | `coai` | [`CoAIConfig`](../src/coai/models/language/coai/configuration_coai.py) | Mix dense, sparse, recurrent and latent attention by layer and choose how often to repeat each block. |
| [DeepSeek-V3](../src/coai/models/language/deepseek_v3/modeling_deepseek_v3.py) | `deepseek_v3` | [`DeepseekV3Config`](../src/coai/models/language/deepseek_v3/configuration_deepseek_v3.py) | Low-rank key and value projections pair with shared experts and group-limited routing. |
| [Gemma](../src/coai/models/language/gemma/modeling_gemma.py) | `gemma` | [`GemmaConfig`](../src/coai/models/language/gemma/configuration_gemma.py) | The decoder scales token embeddings and uses offset RMSNorm gains and gated GELU. |
| [Gemma 2](../src/coai/models/language/gemma2/modeling_gemma2.py) | `gemma2` | [`Gemma2Config`](../src/coai/models/language/gemma2/configuration_gemma2.py) | Local and global attention alternate, with soft caps on attention scores and output logits. |
| [Gemma 3 text](../src/coai/models/language/gemma3/modeling_gemma3.py) | `gemma3_text` | [`Gemma3TextConfig`](../src/coai/models/language/gemma3/configuration_gemma3.py) | Local and global grouped attention, separate rotary bases and image-aware masking. |
| [GLM-4-0414](../src/coai/models/language/glm4/modeling_glm4.py) | `glm4` | [`Glm4Config`](../src/coai/models/language/glm4/configuration_glm4.py) | Dense grouped-query decoder with interleaved partial RoPE and RMSNorm on both sides of each residual update. |
| [GLM-5.4 Loop (research)](../src/coai/models/language/glm_loop/modeling_glm_loop.py) | `coai_glm_loop` | [`GlmLoopConfig`](../src/coai/models/language/glm_loop/configuration_glm_loop.py) | Gated passes reuse a middle block of sparse latent attention and MoE layers. Later visits combine first-pass sparse memory with their own local KV window. |
| [GPT-1](../src/coai/models/language/gpt1/modeling_gpt1.py) | `coai_gpt1` | [`GPT1Config`](../src/coai/models/language/gpt1/configuration_gpt1.py) | Post-normalized decoder blocks support the original NumPy archive and a joint multiple- choice objective. |
| [GPT-2](../src/coai/models/language/gpt2/modeling_gpt2.py) | `coai_gpt2` | [`GPT2Config`](../src/coai/models/language/gpt2/configuration_gpt2.py) | Conv1D projections support causal attention, optional cross-attention and cached decoding. |
| [GPT-3](../src/coai/models/language/gpt3/modeling_gpt3.py) | `coai_gpt3` | [`GPT3Config`](../src/coai/models/language/gpt3/configuration_gpt3.py) | Global attention alternates with locally banded layers in a configurable decoder. |
| [gpt-oss](../src/coai/models/language/gpt_oss/modeling_gpt_oss.py) | `coai_gpt_oss` | [`GptOssConfig`](../src/coai/models/language/gpt_oss/configuration_gpt_oss.py) | Grouped queries, attention sinks and routed experts support floating-point and packed MXFP4 weights. |
| [HRM-Text](../src/coai/models/language/hrm_text/modeling_hrm_text.py) | `hrm_text` | [`HrmTextConfig`](../src/coai/models/language/hrm_text/configuration_hrm_text.py) | Two recurrent transformer stacks with gated MHA, selective backpropagation and a distinct KV snapshot per logical layer. |
| [Huginn](../src/coai/models/language/huginn/modeling_huginn.py) | `huginn_raven` | [`HuginnConfig`](../src/coai/models/language/huginn/configuration_huginn.py) | A causal language model with a recurrent Transformer core, an input injection adapter, truncated backpropagation and separate KV histories at each visit. |
| [Kimi K2](../src/coai/models/language/kimi_k2/modeling_kimi_k2.py) | `kimi_k2` | [`KimiK2Config`](../src/coai/models/language/kimi_k2/configuration_kimi_k2.py) | Latent attention and shared experts with global sigmoid routing, a dense prefix and K2 YaRN geometry. |
| [Llama](../src/coai/models/language/llama/modeling_llama.py) | `llama` | [`LlamaConfig`](../src/coai/models/language/llama/configuration_llama.py) | Grouped queries share keys and values across heads with configurable rotary frequency scaling. |
| [Llama 4 text](../src/coai/models/language/llama4/modeling_llama4.py) | `llama4_text` | [`Llama4TextConfig`](../src/coai/models/language/llama4/configuration_llama4.py) | Grouped-query attention, local rotary layers, global NoPE and shared and routed experts. |
| [MiniMax-M2](../src/coai/models/language/minimax_m2/modeling_minimax_m2.py) | `minimax_m2` | [`MiniMaxM2Config`](../src/coai/models/language/minimax_m2/configuration_minimax_m2.py) | Grouped-query attention normalizes each full query and key projection before rotary embedding. A sigmoid router selects experts with a per-expert bias and mixes their outputs using the original scores. |
| [Mistral](../src/coai/models/language/mistral/modeling_mistral.py) | `mistral` | [`MistralConfig`](../src/coai/models/language/mistral/configuration_mistral.py) | Windowed attention evicts expired keys and values during incremental decoding. |
| [Mixtral](../src/coai/models/language/mixtral/modeling_mixtral.py) | `mixtral` | [`MixtralConfig`](../src/coai/models/language/mixtral/configuration_mixtral.py) | Top-k expert routing dispatches tokens through gated MLPs and exposes load-balancing statistics. |
| [ModernBERT](../src/coai/models/language/modernbert/modeling_modernbert.py) | `coai_modernbert` | [`ModernBertConfig`](../src/coai/models/language/modernbert/configuration_modernbert.py) | A bidirectional encoder alternates global and local rotary attention for masked prediction. |
| [Ouro](../src/coai/models/language/ouro/modeling_ouro.py) | `ouro` | [`OuroConfig`](../src/coai/models/language/ouro/configuration_ouro.py) | A shared decoder stack refines each token over recurrent steps. A learned gate assigns exit probabilities for fixed, adaptive or weighted predictions. |
| [Qwen2](../src/coai/models/language/qwen2/modeling_qwen2.py) | `qwen2` | [`Qwen2Config`](../src/coai/models/language/qwen2/configuration_qwen2.py) | Biased query, key and value projections support per-layer window settings. |
| [Qwen3](../src/coai/models/language/qwen3/modeling_qwen3.py) | `qwen3` | [`Qwen3Config`](../src/coai/models/language/qwen3/configuration_qwen3.py) | Per-head query and key normalization allow an independent attention head width. |
| [Qwen3.5 Text](../src/coai/models/language/qwen3_5/modeling_qwen3_5.py) | `qwen3_5_text` | [`Qwen3_5TextConfig`](../src/coai/models/language/qwen3_5/configuration_qwen3_5.py) | Combine Gated DeltaNet with gated full attention and a dense SwiGLU block. |
| [Qwen3.5 MoE Text](../src/coai/models/language/qwen3_5_moe/modeling_qwen3_5_moe.py) | `qwen3_5_moe_text` | [`Qwen3_5MoeTextConfig`](../src/coai/models/language/qwen3_5_moe/configuration_qwen3_5_moe.py) | Reuse the hybrid text stack with packed top-k experts and a gated shared expert. |
| [Qwen3 MoE](../src/coai/models/language/qwen3_moe/modeling_qwen3_moe.py) | `qwen3_moe` | [`Qwen3MoeConfig`](../src/coai/models/language/qwen3_moe/configuration_qwen3_moe.py) | Rotary grouped-query attention with per-head QK normalization, optional dense layers and a sparse SwiGLU expert bank with joint load balancing. |
| [T5](../src/coai/models/language/t5/modeling_t5.py) | `coai_t5` | [`T5Config`](../src/coai/models/language/t5/configuration_t5.py) | A shared embedding table and relative position biases support cached encoder-decoder generation. |

### Sequence modeling

Feature encoders, structured state spaces and hybrid attention stacks. Filter with `coai-models --domain sequence_modeling`.

| Implementation | Model type | Configuration | Core methods |
| --- | --- | --- |
| [Encoder](../src/coai/models/sequence_modeling/encoder/modeling_encoder.py) | `coai_encoder` | [`EncoderConfig`](../src/coai/models/sequence_modeling/encoder/configuration_encoder.py) | Continuous feature sequences drive bidirectional encoding and teacher-forced sequence decoding. |
| [Jamba](../src/coai/models/sequence_modeling/jamba/modeling_jamba.py) | `coai_jamba` | [`JambaConfig`](../src/coai/models/sequence_modeling/jamba/configuration_jamba.py) | Interleave attention and state space layers with dense or sparsely routed feed-forward blocks. |
| [Mamba-2](../src/coai/models/sequence_modeling/mamba2/modeling_mamba2.py) | `coai_mamba2` | [`Mamba2Config`](../src/coai/models/sequence_modeling/mamba2/configuration_mamba2.py) | Compare chunked state space duality with recurrent updates and isolate packed document boundaries. |

### Video generation

Text-conditioned spatiotemporal diffusion, latent flow objectives and causal video codecs. Filter with `coai-models --domain video_generation`.

| Implementation | Model type | Configuration | Core methods |
| --- | --- | --- |
| [Wan2.1](../src/coai/models/video_generation/wan/modeling_wan.py) | `wan` | [`WanConfig`](../src/coai/models/video_generation/wan/configuration_wan.py) | Text-conditioned 3D diffusion Transformer, causal RGB video VAE and shifted flow sampling. |

### Vision-language models

Generate text from interleaved images, video and language with request-local KV state. Filter with `coai-models --domain vision_language`.

| Implementation | Model type | Configuration | Core methods |
| --- | --- | --- |
| [Gemma 3 vision and language](../src/coai/models/vision_language/gemma3_vl/modeling_gemma3_vl.py) | `gemma3` | [`Gemma3Config`](../src/coai/models/vision_language/gemma3_vl/configuration_gemma3_vl.py) | Pooled SigLIP image tokens, bidirectional image blocks and alternating local and global text attention. |
| [Idefics3](../src/coai/models/vision_language/idefics3/modeling_idefics3.py) | `idefics3` | [`Idefics3Config`](../src/coai/models/vision_language/idefics3/configuration_idefics3.py) | Interleave spatially merged SigLIP patch features with text in a causal Llama decoder. |
| [InternVL](../src/coai/models/vision_language/internvl/modeling_internvl.py) | `internvl` | [`InternVLConfig`](../src/coai/models/vision_language/internvl/configuration_internvl.py) | Encode dynamic image tiles and thumbnails with InternVision, then use pixel unshuffle and an MLP to insert visual features into a Llama or Qwen2 decoder. |
| [Llama 4 Scout and Maverick](../src/coai/models/vision_language/llama4_vl/modeling_llama4_vl.py) | `llama4` | [`Llama4Config`](../src/coai/models/vision_language/llama4_vl/configuration_llama4_vl.py) | Tile-level vision encoding, early fusion and sparse text decoding with layout-aware KV reuse. |
| [LLaVA 1.5](../src/coai/models/vision_language/llava/modeling_llava.py) | `llava` | [`LlavaConfig`](../src/coai/models/vision_language/llava/configuration_llava.py) | A CLIP tower and a two-layer projector insert image features into a causal Llama decoder. |
| [LLaVA-NeXT 1.6](../src/coai/models/vision_language/llava_next/modeling_llava_next.py) | `llava_next` | [`LlavaNextConfig`](../src/coai/models/vision_language/llava_next/configuration_llava_next.py) | Vicuna decodes text from a global CLIP view and unpadded high-resolution tiles with learned row separators. |
| [Native LLaVA-NeXT-Video with a shared CLIP tower and Vicuna decoder.](../src/coai/models/vision_language/llava_next_video/modeling_llava_next_video.py) | `llava_next_video` | [`LlavaNextVideoConfig`](../src/coai/models/vision_language/llava_next_video/configuration_llava_next_video.py) | https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llava_next_video |
| [LoopVL](../src/coai/models/vision_language/loopvl/modeling_loopvl.py) | `loopvl` | [`LoopVLConfig`](../src/coai/models/vision_language/loopvl/configuration_loopvl.py) | Penguin visual encoding, query-conditioned visual anchors and nested HRM-Text loops with text-only generation. |
| [Ministral 3](../src/coai/models/vision_language/ministral3/modeling_ministral3.py) | `ministral3_vl` | [`Ministral3Config`](../src/coai/models/vision_language/ministral3/configuration_ministral3.py) | Pixtral encodes variable-size images with isolated attention and merges adjacent patches. A grouped-query Ministral 3 decoder combines the visual cells and text using YaRN and position-dependent query scaling. |
| [Mistral3](../src/coai/models/vision_language/mistral3/modeling_mistral3.py) | `mistral3` | [`Mistral3Config`](../src/coai/models/vision_language/mistral3/configuration_mistral3.py) | Pixtral encodes variable-size images with 2D rotary positions and isolated attention. Mistral Small 3.1 merges adjacent patches and interleaves the projected cells, row delimiters and text in a causal Mistral decoder. |
| [Llama 3.2 Vision](../src/coai/models/vision_language/mllama/modeling_mllama.py) | `mllama` | [`MllamaConfig`](../src/coai/models/vision_language/mllama/configuration_mllama.py) | Fuse tiled vision features with causal language states using gated cross-attention. Source https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct |
| [PaliGemma and PaliGemma 2](../src/coai/models/vision_language/paligemma/modeling_paligemma.py) | `paligemma` | [`PaliGemmaConfig`](../src/coai/models/vision_language/paligemma/configuration_paligemma.py) | Use SigLIP image tokens and a bidirectional Gemma or Gemma 2 prompt to generate causal text answers. |
| [Qwen2.5-VL](../src/coai/models/vision_language/qwen2_5_vl/modeling_qwen2_5_vl.py) | `qwen2_5_vl` | [`Qwen2_5_VLConfig`](../src/coai/models/vision_language/qwen2_5_vl/configuration_qwen2_5_vl.py) | Generate text from images and video with windowed vision attention and time-aware multimodal rotary positions. |
| [Qwen3.5 MoE multimodal generation.](../src/coai/models/vision_language/qwen3_5_moe_vl/modeling_qwen3_5_moe_vl.py) | `qwen3_5_moe` | [`Qwen3_5MoeConfig`](../src/coai/models/vision_language/qwen3_5_moe_vl/configuration_qwen3_5_moe_vl.py) | https://huggingface.co/Qwen/Qwen3.5-35B-A3B |
| [Qwen3.5 multimodal generation.](../src/coai/models/vision_language/qwen3_5_vl/modeling_qwen3_5_vl.py) | `qwen3_5` | [`Qwen3_5Config`](../src/coai/models/vision_language/qwen3_5_vl/configuration_qwen3_5_vl.py) | A vision encoder, hybrid text decoder and optional dense draft module. See https://huggingface.co/Qwen/Qwen3.5-0.8B for the released architecture. |
| [Qwen3-VL](../src/coai/models/vision_language/qwen3_vl/modeling_qwen3_vl.py) | `qwen3_vl` | [`Qwen3VLConfig`](../src/coai/models/vision_language/qwen3_vl/configuration_qwen3_vl.py) | Fuse dynamic-resolution image and video features with a causal text decoder using interleaved MRoPE and DeepStack. |
| [SmolVLM](../src/coai/models/vision_language/smolvlm/modeling_smolvlm.py) | `smolvlm` | [`SmolVLMConfig`](../src/coai/models/vision_language/smolvlm/configuration_smolvlm.py) | Encode images and sampled video frames with a masked SigLIP tower, merge local patches by pixel shuffle and interleave the projected views with text in a causal Llama decoder. |

<!-- END MODEL INDEX -->

## Train on multiple documents

The Mamba-2 reference implementation accepts flattened token IDs and a
cumulative offset vector. Each document begins with empty convolution and
SSD state. No token in one document predicts the start of another. Rows of
equal length run together, without padding or a rectangular attention mask.

```python
import torch
from coai import Mamba2Config, Mamba2ForCausalLM

net = Mamba2ForCausalLM(Mamba2Config(
    vocab_size=41, dim=24, heads=4, layers=2, state_dim=4,
))
tokens = torch.tensor([2, 4, 5, 7, 9, 10, 3])
offsets = torch.tensor([0, 3, 7])
net.loss_packed(tokens, offsets).backward()
```

The [document and prefill tests](../tests/models/test_packed_prefill.py)
compare gradients with separately encoded documents and check the effect of
changing just one document. This implementation reads offsets on the host.

## Use a portable family

BERT, DiT, Dreamer, Encoder, I-JEPA, LLaDA, Mamba-2, MoonViT, ResNet, T5, ViT and V-JEPA
support copying the entire family directory into another Python project.
Keep its `__init__.py`, configuration, modeling and `_standalone.py` files
together. With the copied `bert/` directory on the import path, use
`from bert import BertConfig, BertForMaskedLM`. PyTorch is required.
The installed package uses shared CoAI utilities. The standalone module
supplies those dependencies when the directory is used outside CoAI.

Native models expose optimizer parameter groups, memory and parameter
counts, adapter attachment and merging, and local state export. Install
the `weights` extra to write sharded SafeTensors archives. Always restore
the same task class. The native archive retains CoAI state keys.

```python
from tempfile import TemporaryDirectory
import torch
from coai import BertConfig, BertForMaskedLM

net = BertForMaskedLM(BertConfig(32, dim=24, heads=4, layers=2, hidden_dim=48)).eval()
tokens = torch.randint(0, 32, (2, 8))
with TemporaryDirectory() as folder:
    net.save_pretrained(folder, safe_serialization=True, max_shard_bytes=16384)
    assert BertForMaskedLM.inspect_pretrained(folder).compatible
    restored = BertForMaskedLM.from_pretrained(folder)
    torch.testing.assert_close(net(tokens), restored(tokens))
```

The [isolated import tests](../tests/models/test_portable_families.py) copy
directories into a temporary path and run a fresh isolated interpreter.
They compare outputs with installed models and exercise backward passes.

## Edit a shared implementation

CoAI follows the development pattern described in
[Modular Transformers](https://huggingface.co/docs/transformers/en/modular_transformers).
A small set of source definitions generates readable, checked-in model code.
The wheel imports the resulting definitions directly. No source generator
runs during normal loading or training.

- Maintain the eight rotary decoders in [rotary_decoder.py](../src/coai/nn/rotary_decoder.py)
  and the family-specific sections of their modeling files. The generator
  resolves family options such as QK normalization, biased projections and
  expert routing before writing the classes.
- The generator copies selected kernels from [nn](../src/coai/nn) and the
  encoder, CoAI and Jamba implementations into marked regions. Review the
  region mapping in [expand_models.py](../tools/expand_models.py). Changes
  outside those markers survive regeneration.
- Edit [native_modeling.py](../src/coai/native_modeling.py) for portable
  lifecycle behavior and [checkpoint_utils.py](../src/coai/checkpoint_utils.py)
  for archive validation. Generated `_standalone.py` files name their sources.
- GPT-2 uses a dedicated implementation. Its reference for tensor layout is
  [Transformers 4.57.3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gpt2/modeling_gpt2.py).
  Use [test_gpt2.py](../tests/reference/test_gpt2.py) to compare seeded CPU
  models. The tests do not require public model weights.

Run the following from the checkout after editing shared source.

```sh
python tools/expand_models.py
python tools/expand_models.py --check
python -m pip install -e ".[reference]"
python -m pytest -q tests/models tests/reference
```

The consistency check detects missing region markers and stale files.
The [release workflow](release.md) checks the generated code, compares
the archives with the source tree and exercises an isolated wheel installation.
