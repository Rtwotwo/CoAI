# CoAI 中文快速入门

[🏠 项目首页](../README.md) · [🗂️ 源码结构](architecture.md) · [🧪 评测格式](harness.md)

CoAI 用同一套 PyTorch 接口组织模型、注意力、缓存、微调和评测。
如果你想比较两种注意力，可以只修改配置中的 `patterns`，复用训练和评测代码。

## 验证新模型与蒸馏训练

运行 `python examples/research_updates.py`，用合成数据完成五个模型的训练更新和 OPD、OPSD 两种蒸馏。使用 CUDA 时可追加 `--device cuda`。
通过 `coai-models --series rl --json` 查询每项算法的论文和导入路径。
[📖 输入格式和算法范围](research_updates.md) 说明了自回归解码与双向去噪的区别。

## 先运行一个小模型

在仓库根目录执行：

```powershell
python -m pip install -e .
python -m coai.harness --suite examples/suite.jsonl
python examples/paged_decode.py
python examples/text_families.py
python examples/gpt2_family.py
python examples/frontier_models.py
python examples/attention_families.py
python examples/policy_objectives.py
python examples/evaluate_shards.py
```

第一条命令安装本地开发版。第二条使用随机初始化的小模型输出 JSON 报告，
用于确认流程可以运行，不代表真实模型水平。第三条对照分支请求和完整前向的结果。

## 查找模型和加载本地权重

使用以下命令查看 35 个已注册家族，再筛选支持上游权重交换的模型。
示例会用随机权重完成训练、分片保存、重新加载和增量解码。

```powershell
python -m pip install -e ".[weights]"
coai-models --json
coai-models --task causal_lm --checkpoint-format safetensors
python examples/checkpoint_families.py --family deepseek_v3 --output runs/tiny
python examples/checkpoint_families.py --inspect runs/tiny/deepseek_v3
```

GPT-2、DeepSeek-V3、Gemma、Gemma 2、Llama、Mistral、Mixtral、Qwen2 和稠密 Qwen3 已用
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

打开 [GPT-2 主文件](../src/coai/models/gpt2/modeling_gpt2.py)，按
`GPT2Conv1D`、`GPT2Attention`、`GPT2Block`、`GPT2Model`、
`GPT2ForCausalLM` 的顺序可以跟完一次前向计算。
[对应示例](../examples/gpt2_family.py) 训练一步后，对照两条共享前缀的分支，
再迁移骨干权重做问答。

[家族源码导航](modeling.md) 列出了 35 个模型目录。修改带有
`BEGIN GENERATED` 标记的公共层时，请编辑生成源，再运行
`python tools/expand_models.py` 和 `python tools/expand_models.py --check`。
其中 12 个家族支持单独复制目录，使用 `coai-models --checkpoint-format native_safetensors`
可以查询。它们的分片文件保留 CoAI 参数名。

## 验证扩展算法和 CUDA

[注意力源码导航](../src/coai/nn/attention/README.md) 按缓存结构与检索对象区分实现。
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
| 修改模型结构 | [🧩 解码器配置](../src/coai/models/coai/configuration_coai.py) |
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
执行 [⚡ 首页示例](../README.md#quickstart) 中的训练和保存代码后，可以评测自己的模型：

```powershell
coai-eval --model runs/tiny-coai --suite examples/suite.jsonl --output baseline.json
```

样本使用 token ID 而不是原始字符串。真实评测必须保持词表、分词和样本一致。
`baseline.json` 必须是新文件；CLI 不会覆盖已有报告。
