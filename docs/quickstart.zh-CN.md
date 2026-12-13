# CoAI 中文快速入门

[🏠 项目首页](../README.md) · [🗂️ 源码结构](architecture.md) · [🧪 评测格式](harness.md)

CoAI 用同一套 PyTorch 接口组织模型、注意力、缓存、微调和评测。
如果你想比较两种注意力，可以只修改配置中的 `patterns`，复用训练和评测代码。

## 先运行一个小模型

在仓库根目录执行：

```powershell
python -m pip install -e .
python -m coai.harness --suite examples/suite.jsonl
python examples/paged_decode.py
python examples/text_families.py
python examples/gpt2_family.py
python examples/frontier_models.py
python examples/policy_objectives.py
python examples/evaluate_shards.py
python examples/diamond.py --backbone dit --objective flow
```

第一条命令安装本地开发版。第二条使用随机初始化的小模型输出 JSON 报告，
用于确认流程可以运行，不代表真实模型水平。第三条对照分支请求和完整前向的结果。

## 查找模型和加载本地权重

使用以下命令查看 20 个已注册家族，再筛选支持上游权重交换的模型。
示例会用随机权重完成训练、分片保存、重新加载和增量解码。

```powershell
python -m pip install -e ".[weights]"
coai-models --json
coai-models --task causal_lm --checkpoint-format safetensors
python examples/checkpoint_families.py --family deepseek_v3 --output runs/tiny
python examples/checkpoint_families.py --inspect runs/tiny/deepseek_v3
```

GPT-2、DeepSeek-V3、Llama、Mistral、Mixtral、Qwen2 和稠密 Qwen3 已用
Transformers 4.57.3 生成的小模型做过双向权重对照。真实模型需要自行准备
匹配的本地权重和分词器。默认参数规模很大，CPU 试跑请使用示例中的小配置。
详见[🧰 权重兼容范围](checkpoint_families.md)。

## 从模型实现开始读

打开 [GPT-2 主文件](../src/coai/models/gpt2/modeling_gpt2.py)，按
`GPT2Conv1D`、`GPT2Attention`、`GPT2Block`、`GPT2Model`、
`GPT2ForCausalLM` 的顺序可以跟完一次前向计算。
[对应示例](../examples/gpt2_family.py) 训练一步后，对照两条共享前缀的分支，
再迁移骨干权重做问答。

[家族源码导航](modeling.md) 列出了 20 个模型目录。修改带有
`BEGIN GENERATED` 标记的公共层时，请编辑生成源，再运行
`python tools/expand_models.py` 和 `python tools/expand_models.py --check`。
另外 10 个家族支持单独复制目录，使用 `coai-models --checkpoint-format native_safetensors`
可以查询。它们的分片文件保留 CoAI 参数名。

## 按目的阅读

| 想做什么 | 从这里开始 |
| --- | --- |
| 修改模型结构 | [🧩 解码器配置](../src/coai/models/coai/configuration_coai.py) |
| 了解压缩注意力、共享索引和视频前缀 | [🌌 稀疏模型指南](frontier.md) |
| 比较在线策略更新与离线偏好学习 | [🎯 训练目标](policy.md) |
| 训练像素世界模型、恢复断点并规划动作 | [💎 DIAMOND 实验指南](diamond.md) |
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
