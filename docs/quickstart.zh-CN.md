# CoAI｜开发者共创，AI 跨任务协同

**Co-create AI. Connect Tasks.**

[🏠 项目首页](../README.md) · [🗂️ 源码结构](architecture.md) · [🧪 评测格式](harness.md)

**CoAI 中的 Co 取自英文前缀 co-，意为「共同、联合」。** 我们希望让开发者一起学习、构建 AI，也让 AI 的多种能力协同完成一件事。

**开发者共创。** 我们在开源社区一起学习 AI，用 PyTorch 把[📄 论文](lineages.md)里的想法写成[🗂️ 能运行的代码](modeling.md#implementation-map)。
有人实现新算法，有人验证结果，也有人把复杂的原理讲清楚。你可以从一个 CPU 示例开始，和大家[🤝 一起开发](../.github/CONTRIBUTING.md)。

**AI 跨任务协同。** 我们希望把多种能力连接起来，共同解决一个问题。比如，让 AI 先读懂一张图，再查阅文档核对图中数据，最后根据你指出的新细节修正解释。
目前可以分别体验[📷 多模态理解](vision_language.md)、[🛠️ 工具调用](agentic_generation.md)和[🎙️ 实时纠正](live.md)。

从一个能在 CPU 上跑的[📦 包裹分拣示例](../examples/connected_tasks.py)开始。模型看同一张图，分别判断包裹的颜色和所在的传送带。分拣规则把两个答案合成一条指令。你可以改进识别模型，也可以只改分拣规则，无需重新训练。

## 安装与查找

在仓库根目录安装开发版，再查看本机可用的模型。

```powershell
python -m pip install -e .
python examples/connected_tasks.py
coai-models --list-domains
coai-models --domain vlm --task image_classification
coai-models --modality video --json
coai-models --mechanism jepa
```

## 选择模型尺寸并开始训练

同一家族共用模型代码。通过 [尺寸目录](../src/coai/training/scales) 选择配置，
通过 [训练配方](recipes.md) 选择数据、损失、优化器和学习率计划。
`plan` 只在 meta 设备上构建模型结构，`run` 才会为权重分配实际存储。

```sh
coai-train list --family llama
coai-train plan --model llama-3.1-405b
coai-train run --recipe examples/recipes/llama_debug.json --data examples/recipes/tokens.jsonl --checkpoint run.pt --stop-after 1
coai-train run --recipe examples/recipes/llama_debug.json --data examples/recipes/tokens.jsonl --checkpoint run.pt --resume --export model
python examples/recipe_smolvlm.py
python examples/recipe_moe_video.py
coai-train plan --recipe examples/recipes/qwen35_397b_plan.json --world-size 8
```

已提供 39 个公开模型配置和 17 个小型配置。千亿参数档按实际模块统计参数，
多进程训练采用 DDP，每个进程保留完整副本。增加进程数不会降低单卡的模型存储需求。
图文训练可直接向 `RecipeTrainer.step` 传入带答案标签的处理器输出。
[Llama 4](llama4.md) 提供 Scout 和 Maverick 的基础版与指令版。
安装后运行 `coai-train verify-llama4` 即可离线核验结构，默认不读取或下载权重。
[训练示例](../examples/recipe_llama4.py) 演示冻结两个主干、训练投影层和断点恢复。
[LLaVA 1.5](llava.md) 和 [LLaVA-NeXT](llava_next.md) 均提供 7B 和 13B。
[LLaVA-NeXT-Video](llava_next_video.md) 支持 7B 规格和图文、视频混合训练。[SmolVLM2](smolvlm_video.md)
提供 256M、500M 和 2.2B。Qwen3.5 MoE 提供 35B、122B 和 397B。
模型名沿用发布方的命名，规划结果包含视觉塔、所有专家和已启用的多 Token 预测头。
[视频训练示例](../examples/recipe_moe_video.py) 用小模型演示混合输入、文本监督与断点恢复。

[Ministral 3](ministral3.md) 提供 3B、8B、14B 三种基座配置。
[Mistral Small 3.1 和 3.2](mistral3.md) 共用 24B 结构。
只训练视觉连接层时，在配方中设置 `"trainable_scope": "connector"`。
[训练计划](connector_training.md) 会分别统计全部权重、可训练参数、梯度和优化器状态。

```sh
coai-train plan --model ministral-3-14b
coai-train plan --recipe examples/recipes/llava_next_connector.json
coai-bench anyres
coai-bench video-groups --family llava_next_video
coai-bench session-pressure --family qwen3_vl
coai-bench live --family llama4 --local-edits --repeats 1
coai-bench image-edits --repeats 1
coai-bench prefill --family llama4 --repeats 1
coai-bench continuous --family llama4 --repeats 1
coai-bench paged-continuous --family llama4 --repeats 1
coai-bench shared-pages --family llama4 --repeats 1
coai-bench shared-prefill --family llama4 --repeats 1
coai-bench paged-suffix --family llama4 --repeats 1
coai-bench packed-suffix --family llama4 --repeats 1
coai-bench vision-suffix --family llama4 --repeats 1
coai-bench host-planning --family llama4 --repeats 1
coai-bench prepared-images --family llama4 --repeats 1
coai-bench image-spans --family qwen3_vl --repeats 1
coai-bench image-planning --family mistral3 --repeats 1
coai-bench vision-budget --family mistral3 --repeats 1
coai-bench prefix-streams --family llama4 --repeats 1
coai-bench expert-decode --device cpu --tokens 1 8 9 --repeats 1
coai-bench split-decode --device cpu --lengths 512 2048
coai-bench video-groups --family qwen3_5_moe --hybrid-policy adaptive
coai-bench vision-context --family ministral3_vl --boundaries 127 128 129
```

[局部改图实验](anyres.md) 统计实际送入 CLIP 的图块数。
[Llama 4 双会话回放](image_edits.md) 在预填充和解码中途分别换图，核对逐层 KV、可见输出和缓存占用。
有 NVIDIA GPU 时可用 `coai-bench image-edits --device cuda --expert-backend cuda` 检查专家算子。
训练和旧配置继续使用原路径。
[📥 变长图文预填充](prefill.md) 支持十个家族，按请求返回排队时间、首词延迟和所在批次的显存峰值。
用 `resident_bytes` 预留跨请求缓存，用 `max_forward_tokens` 限制冷启动时单次前向的规模。
KV 预算不含模型权重、图像、激活和临时工作区。可直接运行 [多请求续写示例](../examples/prefill.py)。

[🔄 连续批处理](continuous.md) 允许在两次解码之间加入或取消请求。运行
[中断与复用示例](../examples/continuous.py) 可以查看请求 ID 和逐个 token 的输出。
十个家族的 [GPU 实测数据](benchmarks/continuous-3060.json) 同时记录总耗时、
首词延迟和后续输出间隔。选择并发量时要兼顾三项指标。

[🧩 分页解码](paged_continuous.md) 提供 PyTorch 对照与原生 CUDA 实现。
运行 [图文请求示例](../examples/paged_continuous.py) 可以核对两条路径的输出。

相同图片和问题并发到达时，可在分页后端开启 `share_prefix_pages=True`。
[🗂️ 共享前缀示例](../examples/shared_pages.py) 演示了修改问题、取消原请求和中途加入。
[📊 实测结果](shared_pages.md) 分别列出固定池容量、活跃 KV 占用、首步和整轮耗时。

多张不同图片同时到达时，可在共享页基础上设置 `batch_shared_prefill=True`。
[🖼️ 批量预填充示例](../examples/shared_prefill.py) 对照逐条和批量输出。
[📋 使用说明](shared_prefill.md) 列出预算、精度限制和 CUDA 写入条件。

修改问题或追加图片时，可在共享页模式下传入 `direct_suffix=True`。
模型直接读取已匹配的 KV 页，仅计算未命中的部分。默认仍使用连续缓存恢复。
[🧪 运行示例](../examples/paged_suffix.py) 会比较两条路径的输出与分数。
[📋 使用说明](paged_suffix.md) 列出适用家族、显存统计口径和回退方法。

多个问题共享已有图片时，在上述直接读取选项上加 `batch_suffix=True`，
即可合并长度不同的后缀。用 `max_packed_suffix_tokens` 限制每次合并的新增位置数。
[⚡ 示例](../examples/packed_suffix.py) 对照逐条和合并结果。
[📋 说明](packed_suffix.md) 包括 SmolVLM-256M 离线复验命令及显存开销。

即使问题开头不同，同一会话也能复用相同图片的视觉投影。用
`batch_vision=True` 开启同批去重。默认不保留跨批投影，设置
`vision_cache_bytes` 可单独分配缓存。冷启动合批会增大临时显存开销，
可从 `max_vision_batch_images=1` 开始测试。
[🖼️ 调用示例](../examples/vision_suffix.py) · [📊 真实权重测试](vision_suffix.md)

共享分页时可选 `plan_on_cpu=True`。提交阶段在 CPU 校验图文边界和内容，
执行部分命中时只传入必要的后缀及元数据。请分别测量提交与执行耗时。
[🧭 CPU 规划说明](host_planning.md) · [🧪 Mistral 3 示例](../examples/host_planning.py)

同一张图片要问多次时，可以用 `prepare_image` 登记一次，再把句柄放进后续请求。
这个功能默认关闭。设置 `max_prepared_image_bytes` 后，登记的 CPU 张量和排队副本分别计费。
会话结束时调用 `clear_namespace`，一起回收句柄、视觉投影和可复用的 KV。
[🖼️ 图像复用说明](prepared_images.md) · [🧪 LLaVA 示例](../examples/prepared_images.py) · [📊 实测数据](benchmarks/smolvlm-prepared-3060.json)

同一组图片反复换位置时，可在分页共享和 CPU 规划基础上开启 `reuse_image_spans=True`。
登记时会先验证图像布局。后续提交复用图像标识，并按新的文字和图像顺序计算语言模型的位置及缓存键。
单次使用可能不划算，可用 `coai-bench image-spans` 单独比较首次登记和后续提交的成本。
[🧩 图像位置与缓存](image_spans.md) · [🧪 Qwen3-VL 换图示例](../examples/image_spans.py)

同一个请求里既有横图又有竖图时，按最大宽高补齐会占用额外空间。
启用共享队列后，已登记且像素类型一致的图片可以直接按分块规划。文字位置和缓存键仍按本次请求计算。
[🖼️ 多图规划](image_planning.md) · [🧪 Mistral 3 示例](../examples/image_planning.py)
`coai-bench image-planning` 会分别记录提交时的拼接字节和等待期间保留的 CPU 张量。

限制单次视觉编码时，在 `batch_vision=True` 的基础上设置
`max_vision_batch_bytes` 和 `max_vision_batch_patches`。调度器会在 CPU 上规划，
先复用已缓存的投影，再对未命中的图片分批。单个不可拆分的输入超过上限时，
`submit()` 会在入队前抛出 `BufferError`。用 `vision_work_info()` 查看实际输入峰值，
用 `coai-bench vision-budget` 对照首个 token 的耗时和增量显存。
[🧮 分批规则与实测](vision_budget.md) · [🧪 横竖图混排示例](../examples/vision_budget.py)

LLaVA-NeXT 可在单张图内部按裁剪块分批。直接调用模型或构建
`MultimodalPrefixCache` 时设置 `max_tiles_per_call=2`。使用
`ContinuousBatcher` 时设置 `max_vision_batch_tiles=2`。
一张 2 × 2 的细节图含一个全图视图和四个局部视图。修改一角后，
开启独立图块缓存可复用其余三个局部视图，解码器仍会重算变更位置后的内容。
[🧩 图块预算与实测](anyres_budget.md) · [🧪 调用示例](../examples/anyres_budget.py)

LLaVA、LLaVA-NeXT 和视频版可选择 `attention_backend="sdpa"`。对完全可见的
输入，解码器会省去冗余的填充掩码。有填充或需要限定单次计算规模时，可再设
`text_query_chunk_size=128`。该参数控制每次计算的查询行数，保留完整的可见历史。
用 `coai-bench anyres-queries` 对照预填充、改字、改图与原请求恢复。
[📊 显存与耗时](anyres_queries.md) · [🧪 双图示例](../examples/anyres_queries.py)

多图、视频和纯文本请求一起到达时，可以用 `LlavaBatcher` 按展开后的长度分组，
给整批请求预留续写空间。支持暂停、删去已完成的请求和复制候选分支。
`coai-bench llava-batches` 会在同一份 KV 预算下比较逐条、分组和整批补齐三种策略。
[🧩 批处理与显存实测](llava_batches.md) · [🎬 视频分支示例](../examples/llava_batches.py)

分支切换前，用 `engine.plan_repack(batch, rows)` 预估新旧 KV 共存的字节数。
传入 `max_overlap_kv_bytes` 后，分组策略会在上限内重新计算分组，空间不足时提前拒绝。
`coai-bench llava-repack` 单独测量切换峰值、旧缓存释放量与续写一致性。
[📦 分支预算和实测数据](llava_repack.md)

[🎞️ 保留 Qwen 视频请求](qwen_batches.md) 并[🌿 分叉两条文本回答](../examples/qwen_batches.py)。
`coai-bench qwen-batches --family qwen2_5_vl` 可检查修改帧间隔后的位置变化。
把模型换成 `qwen3_vl`，可以比较修改时间戳和替换一帧各需重算多少 token。
两个命令都使用本地随机小模型。

[🧮 比较缓存淘汰策略](prefix_pressure.md) 可运行
`coai-bench prefix-pressure --family llava_next_video --budget-percent 75 150 250`。
报告分别统计语言重算量、视觉编码量和实际耗时。
[🌿 分叉示例](../examples/prefix_pressure.py) 演示共享条目被淘汰后如何从已保留的请求继续回答。

[🧠 Qwen3.5 混合缓存](hybrid_pressure.md) 分开计算注意力 KV、FP32 循环矩阵和卷积历史。
运行 `python examples/hybrid_pressure.py --family qwen3_5_moe` 可以先估算大模型配置的缓存用量，再用随机小模型分叉视频回答。
`coai-bench hybrid-pressure` 会对照四种检查点布局，报告可恢复前缀、重放量和预填充耗时。

[⏱️ 长上下文连续编辑](bounded_replay.md) 比较文本中部、分块边界、视频帧和时间戳变化时的计算量。
运行 `python examples/bounded_replay.py`，观察同一批里的短文本如何影响视频缓存。
`bounded` 限制仍驻留的公共块需要回放的 token 数量。
`budgeted` 会先计算同批各行的末尾状态需要多少空间，再分配额外检查点。

[🎞️ 多条视频回答共享 KV](hybrid_sharing.md) 支持 Qwen3.5 稠密和 MoE 模型。
使用 `share_hybrid_kv=True` 启用逐字节匹配，默认关闭。
运行 `python examples/hybrid_sharing.py` 查看分支缓存和清空后的续写，
或用 `coai-bench hybrid-sharing` 对照两种预算下的内存、重复命中和预填充时间。

分页模式会预先分配完整页池。限制预算时，请同时考虑预填充和视觉编码器的临时显存。
安装后可在源码目录运行 `python -I tools/verify_catalog.py --max-parameters 0`，
用 meta 设备检查各模型结构。

[跨流前缀复用](prefix_streams.md) 支持在写入流上调用 `handoff()`，在每条读取流上调用 `acquire()`。
同一图文提示的多个候选答案可通过 `MultimodalHarness.score_borrowed()` 直接读取已有 KV。
默认串行计分。传入独立 CUDA 流即可分别调度多个候选。
[专家解码基准](expert_decode.md) 记录真实调用路径，可在部署前测量适合本机的 `expert_max_rows`。
[视频编辑回放](video_groups.md) 对照整段与分组缓存，逐层核验视觉输入、解码状态和续写结果。
LLaVA-NeXT-Video 可复用单帧，Qwen3 系列按完整的时间卷积窗口复用。
[长上下文实验](visual_context.md) 把第二张图片放在指定的词元位置，
分别检查图像追加、替换、增量解码和逐层 KV。

安装 `.[weights]` 后，选择一个尚不存在的 `visual` 目录，即可离线验证
[多模态训练](visual_data.md)。第一步用单图监督两个答案词元，恢复后再读入
一段三帧视频，累计监督五个词元。更改图片或视频内容后，恢复检查会报错。

```sh
python examples/recipe_visual_data.py --write-fixture visual
coai-train run --recipe visual/recipe.json --data visual/train.jsonl --checkpoint visual/run.pt --stop-after 1
coai-train run --recipe visual/recipe.json --data visual/train.jsonl --checkpoint visual/run.pt --resume --export visual/model
```

## 跨领域模型系列

| 系列 | 可直接调用的模型 | 使用方法 |
| --- | --- | --- |
| [🧩 JEPA](../src/coai/models/jepa/README.md) | I-JEPA、LeJEPA、V-JEPA、[V-JEPA 2-AC](vjepa2_ac.md)、V-JEPA 2.1、P-JEPA、MJEPA、[Music-JEPA](music_jepa.md)、VL-JEPA、LeWM、LeWAM、H-JEPA | 导入 `coai.models.jepa`，用 `JEPAHarness` 训练 |
| [🌍 JEPA 世界模型对照](../src/coai/models/jepa/dreamer) | DreamerV3 | 使用 RSSM 和想象轨迹，对比联合嵌入预测方法 |
| [💬 GPT](lineages.md#gpt-implementations-and-evaluation) | GPT-1、GPT-2、GPT-3、GPT-oss | 用 `AutoModelForCausalLM` 创建本地模型 |
| [🇨🇳 国产语言模型](lineages.md#chinese-language-model-families) | Qwen2、Qwen3、[Qwen3 MoE](qwen3_moe.md)、[Qwen2.5-VL](qwen2_5_vl.md)、Qwen3-VL、[Qwen3.5 图文与视频](qwen3_5_vl.md)、[Qwen3.5 MoE 多模态模型](qwen3_5_moe_vl.md)、Qwen3.5 稠密与 MoE 文本模型、DeepSeek-V3、GLM-4-0414、Kimi K2 | 训练、保存、重载小模型并检查专家路由 |

`--family` 查询本地可构建的模型。`--series` 还会列出相关组件和托管接口。
`--family jepa` 包含 Dreamer 对照组，`--mechanism jepa` 只返回使用 JEPA 机制的模型。
两种查询都可叠加任务或输入类型。LeWM 学习潜状态转移，LeWAM 还学习动作流，并用潜状态预测改进候选动作序列。

```powershell
coai-models --family jepa --task world_modeling
coai-models --family gpt
coai-models --family chinese_llm
coai-models --series chinese_llm
python examples/world_action.py
python examples/chinese_decoders.py
```

示例使用随机初始化的小模型。Kimi K2 的验证覆盖浮点计算路径，加载官方 FP8 分片前需要另行转换。
MiniMax Lightning、MSA2、Qwen Gated DeltaNet 和 DeepSeek CSA2 等实现可通过注意力库单独调用。

## 边生成边接收新输入

运行 [Skydive 调度示例](../examples/skydive.py)，观察用户在回答中途修正问题时，
哪些输出会被丢弃。接着用两个本地小模型回放同一种打断，比较独立 KV 和跨请求复用。
最后一条命令测量低精度预测与 FP32 的差异。三条命令都能在 CPU 上运行。

```sh
python examples/skydive.py
coai-bench live --family internvl --family mistral3 --tokens 4 --repeats 1
coai-bench precision-replay --family smolvlm --groups 1 --seeds 17
coai-bench live --family llava --tokens 3 --repeats 1
coai-bench live --family llava_next --tokens 3 --repeats 1
coai-bench patch-positions --family smolvlm --groups 1 --seeds 17
coai-bench video-prefix --family smolvlm --frames 6 --windows 3
coai-bench video-prefix --family smolvlm --frames 6 --windows 3 --compare-storage
```

[调度器](skydive.md)接受图像、文字和带时间戳的语音转写。模型每次只走一步，
调用方在显示缓冲区内容前用 `is_current` 检查输出是否仍然有效。
目前需由调用方提供画面和语音转写。查看 [SmolVLM 完整权重回放](live.md)
和 [小模型精度对照](precision_results.md) 可以区分两组实验。

| 研究目的 | 本地入口 |
| --- | --- |
| 检查循环层共享权重和各轮 KV | [GLM 循环架构](glm_loop.md) |
| 跟踪稀疏专家路由及训练损失 | [MiniMax-M2](minimax_m2.md) |
| 在 GPT-oss 中拟合、替换和消融特征 | [稀疏自编码器和跨层转码器](interpretability.md) |
| 从文本特征训练流匹配，解码视频帧 | [Wan2.1](wan.md) |

## 多模态输入与文本输出

[Idefics3](idefics3.md) 支持多图与文本交错输入，输出文本。运行
`python examples/idefics3.py` 可训练一步，再从多个候选分支中选择一个继续解码。
[共享分支实测](branches.md) 分别记录了保留的 KV 字节数和临时显存峰值。
运行 `coai-bench branches` 可在本地复验。

[Qwen2.5-VL](qwen2_5_vl.md) 按时间组缓存视频特征。修改一帧只需重新编码受影响的组。
修改采样间隔时，语言层会重新计算从视频开始的 KV。
运行 `python examples/qwen2_5_vl_cache.py` 可以采样、训练一步，并检查旧缓存是否失效。
[7B 权重检查](qwen2_5_vl_weights.md)覆盖 729 个张量的命名和形状。

[多步解码基准](branch_decode.md) 在相同 token 和退出顺序下比较共享与复制 KV。
默认用 PyTorch。在 NVIDIA GPU 上可显式选择单步 CUDA 内核。

[分页 KV 示例](../examples/paged_branches.py) 演示如何从同一段视频生成两个回答，
保留原分支并回退重试。给 `harness.fork` 同时传入 `page_size` 和 `max_pages`，
再用 `batch.plan_advance([1, 1], parents=[0, 0])` 检查每层是否有足够的空闲页。
[分页对照实验](branch_pages.md) 分开记录旧 KV 复制量、预留容量和实测耗时。

[增量页表](page_profile.md) 把各层的页号存放在设备端。给 `harness.fork`
同时设置 `page_size`、`max_pages` 和 `table_mode="incremental"` 即可启用。
`batch.table_bytes` 显示当前批次保留的页表字节数，不含 KV。
[双向图文示例](../examples/paligemma_branches.py) 从同一提示分叉两个回答，
验证原图文区仍双向可见，回答区按因果顺序生成。

```powershell
coai-bench branch-decode --family qwen2_5_vl --device cuda --decode-backend cuda --text-length 4096
python examples/paged_branches.py
coai-bench branch-pages --family qwen2_5_vl --history 31 --page-size 16
python examples/paligemma_branches.py
coai-bench page-profile --family paligemma2 --history 47 --page-size 4
```

[Qwen3-VL](qwen3_media_cache.md) 可在修改时间标签后复用视频投影，同时重算受影响的文本上下文。
运行 `coai-bench prefix --family qwen3_vl --frames 5 --profile`，
可对照[逐阶段测量](prefix_profile.md)中的完整重算、打包 KV 和逐层存储结果。

[Gemma 3](gemma3.md) 同时提供纯文本和图文输入两套入口。文本按因果顺序读取，
每张图片内部双向可见。改动图片后的问题时，图片上下文 KV 可以复用。
改动图片前的指令时，仅可复用与文字无关的视觉投影。
用 `python examples/gemma3.py` 训练一步，再对比两种改写方式。
[缓存实验](gemma3.md#cross-request-measurements) 区分了单个请求持有的 KV、
跨请求存储开销和实测延迟。

用 `coai-models --family loop` 查找循环 Transformer。
[Huginn](huginn.md) 支持按请求选择循环次数和截断反向传播。
[Ouro](ouro.md) 为每个位置预测退出概率，保留全部循环计算。
两者的 `loss` 都支持 `backend="tiled"` 和 [CUDA 词表分块](linear_ce.md)。
`python examples/huginn.py` 会用同一份初始噪声比较整段与分段计算。

[Moshi](moshi.md) 同时建模对话双方的语音编码和文本。
通过 `AutoModelForAudioTextToAudio` 构建，调用 `generate_chunk` 接续会话。
[双工评测](duplex.md) 检查插话前的输出是否受到未来输入影响。
用 `python examples/moshi.py` 可以训练一步并逐帧生成。

[HRM-Text 与 LoopVL](recurrent_depth.md) 都会多次调用同一组 Transformer 层。
每次调用保留独立的 KV。用同一张图回答不同问题时，可以用 `prepare_images`
预先编码一次图像，再按问题重建双向前缀。同一个问题有多个候选答案时，
可用 `MultimodalHarness` 共享前缀并与完整重算对照。

```powershell
python examples/hrm_text.py
python examples/loopvl.py
coai-bench recurrent --image-size 32 --text-length 32
```

[循环深度实测](benchmarks/loopvl-3060.json) 使用随机小模型。384 个图文位置在
4、8、16 个逻辑层下分别占用 0.75、1.5、3 MiB 的 KV。
[V-JEPA 2-AC](vjepa2_ac.md) 输入冻结的逐帧特征、动作和状态。
运行 `python examples/vjepa2_ac.py` 训练一步并预测后续帧的特征。
[离线规划示例](vjepa2_ac_planning.md) 使用交叉熵方法搜索使终点特征接近目标的动作序列。

[Music-JEPA](music_jepa.md) 的训练样例使用预先对齐的频谱、琴键和踏板信号，
可运行 `python examples/music_jepa.py` 验证一次更新和重载。

[Qwen3-VL 实现说明](vision_language.md)和[可运行示例](../examples/qwen3_vl.py)覆盖图片、
视频、纯文本混合批次。使用 `AutoModelForImageTextToText` 构建模型，
`Qwen3VLProcessor` 接收已分词的文本和已归一化的张量。
示例使用随机小模型，训练损失仅覆盖答案部分。

```sh
coai-models --domain vlm --task image_text_to_text
python examples/qwen3_vl.py
python examples/hybrid_multimodal.py
python examples/qwen3_5_vl.py
python examples/qwen3_5_moe_vl.py
python examples/hybrid_cache.py
coai-bench hybrid-cache --family qwen3_5_moe --tokens 64 --policy adaptive --repeats 1
python examples/aya_vision.py --family cohere2
coai-bench aya-vision
python examples/paligemma.py --text gemma2
coai-bench prefix --family qwen3_vl --text-length 512
coai-bench multimodal --choices 8 --frames 4 --text-length 128 --image-size 64
```

`MultimodalHarness.prepare` 保存每个请求的 KV、有效位置掩码和下一个文本坐标。
`score(..., shared=True)` 让多个候选直接读同一份前缀。
`verify` 将缓存分叉和共享前缀两条路径分别与逐项完整前向比较。
计时报告区分了首次预填充和已持有前缀时的耗时。图片占位符相同的请求也可能包含不同像素，
请只对同一输入直接复用已准备的对象。

[Aya Vision 与两代 Cohere](aya_vision.md) 支持多图输入和纯文本混合批次。
通过 `prefill(..., cache=prefix)` 追加图片时，只需编码新增图片。
跨请求前缀树会区分图像投影和上下文 KV。图片前的文字改变后，投影可以复用，受影响的 KV 会重新计算。
运行 `coai-bench live --family aya_vision` 可回放画面更新和用户打断。

[图文后缀分组计算](aya_suffix.md) 会跳过已完全命中的请求，把其余请求按新增 token 数分组。
运行 `python examples/aya_suffix.py` 验证多图续写，或运行 `coai-bench aya-suffix --scenario mixed` 比较逐行与分组开销。
加上 `--max-prefix-kv-bytes 32768` 可比较第三种流式路径。32 KiB 只限制历史 KV 暂存区，总显存和延迟请查看同一次运行的实测结果。
调度时可以分别限制每组 token 数、请求数、补齐比例和图片暂存字节数。实际加速取决于命中情况和设备。

[跨请求复用与 PaliGemma](paligemma.md) 介绍了不同架构的缓存边界。
Qwen3-VL 可以命中相同的文本块和完整媒体段。PaliGemma 与 PaliGemma 2 采用双向图文前缀，
更换问题时必须重新计算语言层 KV，可以用 `model.prepare_images` 保留视觉特征。
`MultimodalPrefixCache` 要求显式指定会话命名空间和容量，按叶节点淘汰旧分支。
`attention_tile_size` 控制 Gemma 2 软截断注意力每次处理的查询行数。

### 分开管理图像和文本 KV

[Llama 3.2 Vision](mllama.md) 的 `model.prepare_images` 一次计算各交叉注意力层的图像 KV。
对同一批图片换问题时，使用 `processor.questions(memory, prompts)` 创建新文本上下文。
更新模型参数后要重新计算图像 KV。默认小模型的视觉门控从零开始，训练示例会展示前两步的视觉梯度。

图片顺序或分组发生变化时，可用 [🖼️ 单图视觉 KV 缓存](mllama_image_reuse.md)。
每次请求独立计算文字能看到哪些图片。模型参数或精度设置变化后，旧缓存会失效。
`coai-bench image-reuse` 分别测量视觉编码次数、预填充、后缀计算和端到端时间。
对多轮重复使用的 CPU 图片，可以先[注册图片](mllama_image_reuse.md#register-images-once)。
即使设备端 KV 被淘汰，仍可从已保存的图块重建。小图的收益有限，建议用
[多轮回放](mllama_snapshots.md) 一起检查首次注册成本、重复哈希量和预填充时间。

```sh
python examples/mllama.py
python examples/mllama_image_reuse.py
coai-bench image-reuse --tokens 64
python examples/mllama_snapshots.py
coai-bench image-snapshots --tile-size 16 --patch-size 4 --tokens 64
coai-bench cross --tokens 128 --chunk-size 32
python examples/qwen3_moe.py
python examples/long_context.py
coai-bench long-context --family qwen3_moe --lengths 127 128 129 1024 --chunk-size 128
```

混合长短请求时，`MllamaBatcher` 按图块数量和文本长度自动分批，最后按原顺序返回候选得分。
`max_kv_bytes` 限制单批提示的 KV 张量字节数，显存峰值还受模型参数、激活和答案长度影响。
如果填充掩码占用较大，可指定 `text_query_chunk_size=128` 并用 `coai-bench cross` 比较耗时与峰值。

[长上下文评测](long_context.md) 对照完整前向、分块预填充与增量解码，逐段核对预测和缓存。
可传入本地检查点及分词结果。长度为 L 的提示至少需要 L + 1 个 ID，最后一个用来验证续写。
[四种模型的 GPU 记录](benchmarks/long-context-3060.json) 使用随机小模型，只用于验证数值和存储开销。

## Attention 独立算法系列

[🔭 注意力源码与参数说明](../src/coai/nn/attn/README.md)按打分方式、多头共享、因果、双向、自回归、循环、潜空间、线性和稀疏九组组织。
因果掩码决定每个位置可以访问哪些键，自回归解码可复用历史 KV，循环注意力跨深度重复应用共享权重。

```powershell
coai-attention --group linear
coai-attention --group sparse --json
coai-models --series attention
coai-bench attention --lengths 32 128
```

[🔬 Attention Lab](attention_lab.md) 会先对照参考实现，再验证完整前向、单步续写和共享前缀的两条分支。
结果按长度列出预填充耗时、单步解码耗时及缓存增长量。加入 `--device cuda` 可测额外峰值显存，
用 `--output attention.json` 保存[同格式的原始记录](benchmarks/attention-3060.json)。

要复测线性注意力的[批量三角求解](attention_lab.md#batching-delta-solves)，请在同一设备上运行以下命令。

```powershell
coai-bench attention --device cuda --operators gdn_single gdn kda_single kda --lengths 128 512 2048 --repeats 11 --warmup 3
```

在[本次单层 FP32 测量](benchmarks/delta-batches-3060.json)中，2,048 个 token 时，
GDN 和 KDA 的批量预填充速度分别是每次处理一个分块的 4.76 倍和 6.21 倍。
批量计算占用更多临时显存，持久缓存大小保持一致。独立算子使用 `chunks_per_batch=1`，
CoAI 和 Qwen3.5 文本模型使用 `delta_chunks_per_batch=1` 即可限制每次求解的分块数。

```python
import torch
from coai import build_attention, list_attention

print([item.key for item in list_attention("linear")])
layer = build_attention("kimi_linear", dim=64, heads=4)
states = torch.randn(2, 16, 64)
assert layer(states).shape == states.shape
```

## 压缩 DeepSeek-V3 和 Kimi K2 的解码缓存

在配置中设置 `mla_cache="latent"`，每个 token 只保存一份归一化的低秩向量和旋转后的位置键。
默认值仍是 `"expanded"`，两种方式使用相同的模型权重。可以先在 CPU 上运行以下命令。

```sh
python examples/mla_cache.py
coai-bench mla --batch 2 --length 257 --suffix 3
```

RTX 3060 Laptop 上的单层随机权重测试中，DeepSeek-V3 的 2,048 个 token
前缀在 FP32 下从 320 MiB 降至 4.5 MiB。32 个 token 的短前缀上，压缩模式反而更慢。
这里统计的是逻辑缓存大小。峰值分配、测量边界和原始数据见[🗜️ MLA 缓存对照](mla_cache.md)。

### 用原生 CUDA 降低注意力中间张量的显存占用

在支持 NVRTC 的 NVIDIA 环境里，设置 `mla_cache="latent_cuda"`。
这条路径沿用相同的压缩缓存，分段计算 softmax，反向传播时重新计算概率。
启用时需要关闭注意力 dropout 和注意力图输出。

```sh
coai-bench mla --device cuda --include-cuda
python examples/mla_backward.py --device cuda
```

在 RTX 3060 Laptop 上测试 DeepSeek-V3 单层随机权重，FP32 下已有 4,096 个
token，再追加 8 个 token。原生 CUDA 将前缀和追加过程的合计峰值从 69.92 MiB
降至 24.27 MiB，中位耗时从 10.34 ms 增至 15.36 ms。两个数字均不计模型权重。
完整命令、梯度误差和适用范围见[⚙️ CUDA MLA 实验](mla_cuda.md)。

## 分层规划、工具调用与语言模型推理

以下三个示例使用本地小模型，无需下载权重。

| 实验 | 命令 | 检查内容 |
| --- | --- | --- |
| [🧭 H-JEPA 多步训练](gpt_jepa.md#hierarchical-rollouts) | `python examples/hjepa_context.py` | 逐层设置历史窗口，对照预测误差与控制动作 |
| [🛠️ Agent GRPO](agentic_generation.md#from-tool-calls-to-policy-updates) | `python examples/agent_grpo.py` | Qwen3 调用本地查询工具，策略损失只计算模型生成的 token |
| [🔍 双模型推测解码](agentic_generation.md#verify-an-independent-draft-decoder) | `python examples/speculative_decoding.py` | 对照贪心结果，查看随机采样的接受率和目标模型调用次数 |

`coai-models --domain jepa` 列出集中存放的 13 个家族，包括 Dreamer 对照模型。
`coai-models --series generation` 查看工具交互和推测解码的来源与调用入口。

## 按源码目录查找

| 目录 | 模型举例 | 适合的任务 |
| --- | --- | --- |
| [📚 lm](../src/coai/models/lm) | BERT、T5、GPT、Qwen、DeepSeek-V3、Mamba-2、Jamba、LLaDA、BD3-LM | 文本编码、自回归生成、序列建模、文本扩散 |
| [🖼️ vlm](../src/coai/models/vlm) | ViT、ResNet、MoonViT、DiT、JiT、Mllama、Qwen3-VL | 纯图像分类与生成、图文和视频问答 |
| [🧩 jepa](../src/coai/models/jepa) | I-JEPA、V-JEPA、MJEPA、VL-JEPA、LeWM、LeWAM、H-JEPA、Dreamer | 表征学习、潜状态推演、分层规划，Dreamer 提供 RSSM 对照 |
| [🎧 alm](../src/coai/models/alm) | Moshi | 语音与文本的全双工建模 |
| [🎞️ vg](../src/coai/models/vg) | Wan | 视频生成 |

独立注意力算法放在 [🔎 nn/attn](../src/coai/nn/attn)，底层加速算子放在
[⚙️ ops](../src/coai/ops)，其中 [⚡ ops/attn](../src/coai/ops/attn) 提供注意力专用算子。
[🧪 harness](../src/coai/harness) 按 `lm`、`vlm`、`attn`、`ops`、`kv` 和 `stream` 组织评测。
运行 `python examples/mllama_shared_rows.py` 可以检查不同问题如何共享同一批图片的投影。
当不同问题只共享部分图片时，运行 `python examples/mllama_index.py` 查看每个图片位置对应的物理地址。
在图文预填充结束后，可用 `state.compact_for_decode()` 保留后续文字能直接访问的图块。
运行 `python examples/mllama_decode.py` 或 `coai-bench image-decode`，查看[裁剪开销与连续解码结果](mllama_decode.md)。
再次提问时需要使用原始视觉缓存。
用 `coai-bench image-index` 对照[索引式视觉 KV](mllama_index.md) 的存储量、峰值显存和候选计分耗时。
运行 `coai-bench image-sharing` 可以比较视觉 KV 存储量、输出误差和耗时。

同一个家族只维护一份源码。例如 VL-JEPA 位于 `models/jepa/vljepa`，按视频输入或 JEPA 机制查询也能找到它。用 `list_architectures` 查看配置名、必填参数和可用任务，无需加载权重。

```python
from coai import list_architectures

for entry in list_architectures(domain="jepa", task="world_modeling"):
    print(entry.package, entry.config, entry.required, entry.tasks)
```

[🗂️ 完整模型索引](modeling.md#implementation-map) 由注册表和各家族的英文说明生成。
新增模型后执行 `python tools/update_model_index.py` 更新索引。
已有代码可继续使用 `from coai import GPT2Model`，也可以通过
`from coai.models.lm.gpt2 import GPT2Model` 找到对应的实现。

## 按显存预算选择训练损失

`coai-bench loss` 可以在 CPU 上验证交叉熵、输入梯度和权重梯度。在 CUDA 上加上显存预算，
工具会从通过校验的方案中选择预算内中位耗时最低的一组。预算用于筛选结果，试跑期间可能超出预算。

```powershell
coai-bench loss --device cuda --tokens 2048 --width 256 --vocab 32768 --budget-mib 72
```

在一台 RTX 3060 Laptop 上，选中的分块为 `2048 × 4096`。仅计输出层前向和反向的额外分配，
该组峰值为 66.10 MiB，中位耗时为 52.51 ms。稠密基线为 768.00 MiB 和 29.65 ms。
[原始记录](benchmarks/linear-loss-3060.json)包含每轮计时与误差。
[训练示例](hybrid_text.md)展示如何把分块损失接到 Qwen3.5。
两种文本模型都完成了公开规格的张量形状核对和小模型数值对照。现在可以从本地多模态 SafeTensors 分片中单独加载文本模型。

## 用有限显存训练 OPD 和 OPSD

[CRISP](privileged_distillation.md) 用带有精简指令的教师快照给学生生成的回答打分。
运行 `python examples/privileged_distillation.py` 可同时比较回答长度和正确率。

[SDPO](sdpo.md) 让教师分支额外看到环境反馈，并给原回答的每个位置打分。
运行 `python examples/sdpo.py` 检查文本训练，或用
`python examples/multimodal_sdpo.py` 验证图文输入、文本采样和梯度更新。

[熵感知在线蒸馏](advanced_opd.md) 和 [轨迹感知策略优化](advanced_policy.md)
分别提供训练器与损失函数。运行 `python examples/advanced_opd.py` 检查教师熵
如何影响蒸馏，再用 `python examples/advanced_policy.py` 对同一批采样做两次策略更新。

```powershell
coai-bench distill
python examples/tiled_distillation.py
python examples/tiled_distillation.py --self-distill --method beta_opsd
```

训练时设置 `OPDConfig(chunk_size=64, vocab_chunk_size=4096)` 即可对有效响应行和词表列分块，
完整保留所有类别的概率贡献。默认仍使用原有的 logits 路径。

在 RTX 3060 Laptop 上，使用 248,320 个类别、128 个响应位置及缩小的随机输出层，
JS 蒸馏在 112 MiB 预算内选中的方案将额外分配峰值从 2,196.00 MiB 降至 86.74 MiB，
中位耗时从 55.97 ms 增至 261.26 ms。测量包括师生两个输出层、损失与学生梯度，
不含骨干、采样和优化器。参见[双词表投影和梯度验证指南](distillation.md)
及[原始实验记录](benchmarks/distill-jsd-3060.json)。

## 只对掩码位置计算扩散语言模型的输出

```sh
python examples/masked_diffusion.py
coai-bench denoise
```

训练示例会为 LLaDA 和 BD3-LM 重放同一批掩码，逐项核对原始损失和模型参数梯度，
再用分块路径更新一次参数。可给 `model.loss` 传入
`projection_loss=MaskedDiffusionLoss()`，显存较小时设置
`MaskedDiffusionLoss(vocab_chunk_size=8192, token_chunk_size=128)`。
从 `coai.losses` 导入该类，原有模型默认值和检查点不变。

在 RTX 3060 Laptop GPU 上，以 1,024 个位置中 128 个被遮盖、词表大小 126,464、
特征宽度 128 的合成输入为例，只投影被遮盖的位置将额外峰值从 1,482 MiB 降至
185.32 MiB。按 8,192 列分块进一步降至 65.89 MiB，代价是增加反向重算。
详见[🎭 训练方法和两组实测](masked_diffusion.md)。

## 降低 JEPA 训练时的显存开销

```sh
coai-bench sigreg
coai-bench sigreg --device cuda --samples 128 --populations 4 --width 192 --projections 1024 --points 17 --tile 64 --tile 256 --tile 1024 --warmup 3 --repeats 9 --budget-mib 8
```

第一条命令在 CPU 上核对损失和特征梯度。第二条使用合成的 LeWM 形状，
按 8 MiB 的额外显存预算筛选实测结果。RTX 3060 Laptop GPU 上，单块处理
1,024 个投影时，CUDA 将峰值从 161.00 MiB 降到 7.01 MiB，中位耗时从
6.45 ms 增至 7.70 ms。测量只覆盖正则项的前向和反向。

LeJEPA、LeWM、LeWAM 和 H-JEPA 均可设置 `sigreg_backend="recompute"`
或 `"cuda"`。旧配置仍沿用原积分网格，选择 `sigreg_quadrature="epps_pulley"`
才会切换到论文配套代码的积分方式。详见[🧩 SIGReg 实现和测量记录](sigreg.md)。

## 对比 MoE 路由损失和梯度

```powershell
coai-bench router
coai-bench router --device cuda --tokens 512 --layers 40 --experts 256 --top-k 8 --tile 128 --tile 512 --warmup 3 --repeats 9
```

第一条命令在 CPU 上核对损失和梯度。第二条使用 40 层、256 个专家、每个 token 选择 8 个专家的合成分数。
在一台 RTX 3060 Laptop 上，默认实现的额外显存分配峰值从 521.25 MiB 降至 60.00 MiB，
前向和反向的中位耗时从 8.57 ms 降至 4.07 ms。该结果只涵盖辅助损失。
[显存预算与实测记录](router_loss.md)也展示了更省显存的分块重算及其额外耗时。

Qwen3 MoE、Qwen3.5 MoE 和 Mixtral 通过 `router_token_chunk_size` 开启分块重算。
Qwen3.5 MoE 默认保留原检查点的路由概率接口。设置 `router_score_mode="logits"` 后，
辅助损失直接使用门控层原始输出，仅执行一次 softmax，专家选择和推理 logits 保持一致。

## 下载权重前先检查 Qwen 文本模型

```sh
python examples/qwen_text_checkpoint.py --public-index
```

这条命令仅读取 Qwen3.5-9B、Qwen3.5-35B-A3B、Qwen3.8-27B 的六份公开 JSON，逐个检查文本参数名。
去掉 `--public-index` 即可用本地随机小模型离线核对 logits 并反向传播，需先安装 `.[weights]`。

已有本地文件时，运行 `coai-models inspect-text ./checkpoint --index-only` 检查配置和索引。
去掉 `--index-only` 会核对所有分片头、形状和精度，并计算文本参数所需字节数。
[📦 文本加载示例](hybrid_text.md#load-text-from-multimodal-checkpoints)展示如何在超出预算时提前退出、限制每次复制的字节数并跳过视觉和 MTP 权重。
全部文本参数仍需放入目标设备，切片上限不能用于推算峰值显存。大模型只核对了索引，未验证完整权重或生成质量。

## 为 Muon 和 NorMuon 选择矩阵迭代方式

```sh
coai-bench muon
python examples/gram_muon.py
coai-bench muon --device cuda --rows 16384 --cols 512 --warmup 4 --repeats 13 --budget-mib 104
```

在 `build_optimizer(model, "muon", ns_backend="gram")` 中启用 Gram 迭代。
默认五步迭代在第二步结束后重建 Gram 矩阵。旧配置继续使用标准迭代。
示例用小型 Kimi K2 验证模型权重和优化器断点恢复。评测单独计时一次矩阵更新，
检查参数改变量、动量和原始梯度。对长宽相差较小的矩阵，建议先测量两种路径。

在 RTX 3060 Laptop GPU 上，用 Kimi K2 的 KV 展开矩阵形状和随机梯度，
一次 Muon 更新的额外峰值从 162 MiB 降至 99 MiB，中位耗时从 24.38 ms
降至 10.09 ms。完整命令、误差阈值和适用范围见[🧮 优化器对照](gram_muon.md)。

## 直接复用一个算法

同一行的奖励来自同一个问题的三个回答。下面用其余两个回答的平均奖励作为基线。

```python
import torch
from coai.rl import relative_advantages

rewards = torch.tensor([[1., 2., 3.], [4., 4., 4.]])
print(relative_advantages(rewards, baseline="leave_one_out"))
```

第一行结果为 `[-1.5, 0, 1.5]`，第二行三个回答同分，优势都为零。
更多用法见 [🎯 强化学习](policy.md)、[🛠️ 优化器](../src/coai/optim) 和 [🧪 示例索引](../examples/README.md)。

## 先运行一个小模型

下面的命令分别演示评测、推理、模型训练和策略更新。

```powershell
python -m coai.harness --suite examples/suite.jsonl
python examples/paged_decode.py
python examples/text_families.py
python examples/gpt2_family.py
python examples/frontier_models.py
python examples/attention_families.py
python examples/policy_objectives.py
python examples/evaluate_shards.py
```

第一条使用随机初始化的小模型输出 JSON 报告，便于检查评测流程。第二条对照分支请求和完整前向的结果。
运行 `python examples/research_updates.py` 可以用合成数据验证多模态学习、扩散模型和 OPD、OPSD 蒸馏。

## 查找模型和加载本地权重

使用以下命令查看 56 个已注册家族，再筛选支持上游权重交换的模型。
示例会用随机权重完成训练、分片保存、重新加载和增量解码。

```powershell
python -m pip install -e ".[weights]"
coai-models --json
coai-models --task causal_lm --checkpoint-format safetensors
python examples/checkpoint_families.py --family deepseek_v3 --output runs/tiny
python examples/checkpoint_families.py --inspect runs/tiny/deepseek_v3
```

GPT-2、DeepSeek-V3、Gemma、Gemma 2、Llama、Mistral、Mixtral、Qwen2、Qwen3、Qwen3 MoE 和 Mllama 已用
Transformers 4.57.3 生成的小模型做过双向权重对照。真实模型需要自行准备
匹配的本地权重和分词器。默认参数规模很大，CPU 试跑请使用示例中的小配置。
详见[🧰 权重兼容范围](checkpoint_families.md)。

## 按技术演进查找实现

[🧬 技术谱系](lineages.md)记录了七个系列的代表性实现。每条记录都包含
年份、来源、Python 入口和实现范围。`local` 可以本地建模，`mechanism`
提供具体算法，`hosted` 需要调用者显式提供客户端和对应的服务权限。

```powershell
coai-models --series jepa
coai-models --series gpt --json
python examples/model_lineages.py
```

示例会在四个本地解码器上训练 LLM-JEPA，再用 H-JEPA 学习三级状态并尝试
闭环规划。输入为随机数据，结果仅用于检查计算流程。GPT-6 系列只提供
[🧪 文本接口评测](harness.md#hosted-text-evaluation)，示例不会发送网络请求。

## 从模型实现开始读

打开 [GPT-2 主文件](../src/coai/models/lm/gpt2/modeling_gpt2.py)，按
`GPT2Conv1D`、`GPT2Attention`、`GPT2Block`、`GPT2Model`、
`GPT2ForCausalLM` 的顺序可以跟完一次前向计算。
[对应示例](../examples/gpt2_family.py) 训练一步后，对照两条共享前缀的分支，
再迁移骨干权重做问答。

[家族源码导航](modeling.md) 列出了 56 个模型目录。修改带有
`BEGIN GENERATED` 标记的公共层时，请编辑生成源，再运行
`python tools/expand_models.py` 和 `python tools/expand_models.py --check`。
其中 12 个家族支持单独复制目录，使用 `coai-models --checkpoint-format native_safetensors`
可以查询。它们的分片文件保留 CoAI 参数名。

## 验证扩展算法和 CUDA

[注意力源码导航](../src/coai/nn/attn/README.md) 按缓存结构与检索对象区分实现。
在 `CoAIConfig.patterns` 里设置 `kimi_linear`、`kimi_k3`、`qwen_gdn` 或
`lightning` 即可调用不同的线性注意力。DeepSeek V4.1 风格的分层检索依次使用
`("csa2", "csa2_refine", "csa2_reuse")`。MiniMax M4 的分块稀疏路径使用 `msa2`。
这些是机制级实现，示例采用随机权重。

```powershell
python examples/algorithm_systems.py
coai-eval --backend checked --suite examples/suite.jsonl
coai-models --mechanism jepa
```

安装支持 NVIDIA CUDA 的 PyTorch 并确认 NVRTC 可用后，运行以下命令。
首次启动会编译随包发布的 CUDA 源码。输出报告需要使用新的文件名。

```powershell
python examples/algorithm_systems.py --device cuda
coai-bench --device cuda --dtype float16 --length 256 --width 64 --warmup 5 --repeats 30 --output kernels.json
```

[算子与训练指南](accelerated.md) 包含各算子的梯度支持、计时方法和适用范围。
稀疏路径的参考实现会展开完整掩码，测得的时间差只适用于该对照。

## 按目的阅读

| 想做什么 | 从这里开始 |
| --- | --- |
| 修改模型结构 | [🧩 解码器配置](../src/coai/models/lm/coai/configuration_coai.py) |
| 了解压缩注意力、共享索引和视频前缀 | [🌌 稀疏模型指南](frontier.md) |
| 比较在线策略更新与离线偏好学习 | [🎯 训练目标](policy.md) |
| 在仓库外验证安装包 | [📦 打包流程](release.md) |
| 看注意力的数学计算 | [🔍 核心算子](../src/coai/nn/functional.py) |
| 对照空洞注意力、分层摘要、RWKV 和相对位置偏置 | [🌠 四层混合示例](../examples/mixer_families.py) |
| 比较共享专家门控和双向 Soft MoE | [🧩 专家模块](../src/coai/nn/experts) |
| 验证序列级策略损失和离策略回报 | [🎯 GSPO 与 V-trace 示例](../examples/sequence_policy.py) |
| 研究长上下文和缓存 | [🌊 流式解码](streaming.md) |
| 训练 MoE 或策略模型 | [🏋️ 训练指南](training.md) |
| 量化模型并使用低秩适配器 | [🎛️ 量化与微调](tuning.md) |
| 让策略受限地调用工具 | [🛡️ Agent 示例](../examples/agent_harness.py) |

## 模型和评测的关系

`AutoModel` 返回骨干网络，`AutoModelForCausalLM` 返回包含词表投影的语言模型。
两者的权重结构不同，应当使用与保存时相同的模型类加载。
执行 [⚡ 首页示例](../README.md#quickstart) 中折叠的语言模型训练与保存代码后，即可用下面的命令评测。

```powershell
coai-eval --model runs/tiny-coai --suite examples/suite.jsonl --output baseline.json
```

样本使用 token ID 而不是原始字符串。真实评测必须保持词表、分词和样本一致。
请为 `baseline.json` 选择新路径，CLI 会保留已有报告。
