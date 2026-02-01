# GQA LLM - 最小可行实现

一个从零开始搭建的 Grouped Query Attention (GQA) 大语言模型，用于深入理解Transformer架构中的核心机制。

## 项目背景

在学习并复现了 Llama 3 和 Llama 4 的最小可行代码后，本项目旨在通过 **从零开始搭建 GQA LLM** 来验证对 Attention 机制的理解。

核心理念：**不管看了多少，要是自己写不出来就是不会**。

## 项目特点

### ✅ 重点关注
- **模型架构搭建**：从 Attention 到 GQA 的完整实现
- **Causal Mask 机制**：深度理解其在**批量计算中的作用**（而不仅仅是"防止偷看未来数据"）
- **自主复现**：每个核心模块都通过手写代码验证理解深度

### ⏭️ 暂交由 AI 处理
- Training pipeline
- Inference optimization
- RoPE (Rotary Position Embedding)
  - 已理解核心思想，后续补充理论基础

## 核心洞察

### Causal Mask 的本质

许多教程只强调 causal mask 的作用是"防止模型看到未来的 token"。但实际上，**其根本作用在于便于批量计算**：

- 在没有 causal mask 的情况下，每个位置都可以 attend 到所有其他位置
- 通过 causal mask 强制 mask 掉上三角矩阵，我们可以：
  1. 用同一个模型权重处理不同长度的序列
  2. 并行计算所有位置的 attention（虽然数学上是有因果关系的，但实现上可以并行）

**只有自己复现一遍，才能真正掌握这个细节**。

## 技术细节

### Multi-Head Attention (MHA)

标准的 attention 机制，每个 head 都有独立的 Q、K、V 投影。

```python
# 伪代码示意
attention = softmax(Q @ K.T / sqrt(d_k)) @ V
```

### Grouped Query Attention (GQA)

对 K、V 进行分组，多个 Q head 共享同一组 K、V，既降低计算成本，又保持性能：

- **标准 MHA**：num_heads 组 Q、K、V
- **GQA**：num_heads 组 Q，但只有 num_kv_heads 组 K、V（num_kv_heads << num_heads）

好处：
- 减少内存占用（特别是 KV cache）
- 加快推理速度
- 在合理范围内保持性能

### Causal Mask 的批量计算优势

在训练过程中，对于长度为 L 的序列，我们可以：

```
位置 0: attend to [0]
位置 1: attend to [0, 1]
位置 2: attend to [0, 1, 2]
...
位置 L: attend to [0, 1, ..., L]
```

通过应用 causal mask（mask 掉上三角）后，我们可以用一个矩阵运算同时计算所有位置，而不需要循环处理。这正是 Transformer 能够高效训练的关键。

## 学习收获

1. ✅ **Attention 的数学本质**：Query、Key、Value 的交互
2. ✅ **Causal Mask 的实现与优化**：为什么能够批量计算
3. ✅ **GQA 相对于 MHA 的改进**：内存与性能的权衡
4. ✅ **Transformer 块的完整堆积**：Attention + FFN + LayerNorm + Residual

## 实验结果

### 1 Epoch 训练输出示例

```
一名少女站在遮风的山壁高崖之间的范迹内结果上，那速环谷上，这里有猫十分钟，伊芙看到一点厚发，这些咒的小姑娘只吃了五处饭，她说道：“伊芙：你很参紧，但如果你现在你自己儿决意，那我会去我也没有料人看到自己不能把这种高兴法结束的设手。”男人的语气表显可有些怀气，“他说话，你要不要忘。”
“那月东西一”他看了眼，说道，“我知道不了？”
“我怎么知道。”伊芙的语气说。
“如果你就没给伊芙也没想到隆科倒承小来她的答应该没小的力吗？”伊芙露手上手去说。
伊芙一字一身稳挂在高台上，大声叫着。
```

## 常见问题

**Q: 为什么不直接用开源库（如 transformers）？**

A: 学习的意义在于**从零开始搭建和理解**。直接使用库无法理解底层机制，特别是 causal mask 在批量计算中的巧妙设计。

**Q: 为什么暂时交给 AI 处理 RoPE？**

A: 当前重点是架构搭建，RoPE 的核心思想已掌握，公式推导留待后续补充。可通过以下资源学习：
- [RoPE 论文](https://arxiv.org/abs/2104.09864)
- Llama 官方实现

**Q: 模型生成的文本质量很差？**

A: 这是正常的。只训练 1 epoch 的小模型本不该期望生成高质量文本。项目重点在于 **验证架构的正确性**，而不是文本生成能力。

## 参考资源

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)

## License

MIT

---

**最后的话**：理解深度不在于读了多少论文或教程，而在于能否从零开始自己实现。希望通过本项目，你也能有相似的体悟。