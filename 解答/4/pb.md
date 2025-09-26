## 4 注意力

*出题人：梁栢杰*

本题围绕自注意力机制的核心概念、实现方法及应用展开，考查对该机制的理解与实践能力。

### 小题1：概念与公式阐述

1. **词嵌入（Word Embedding）**：
    - 请解释词嵌入的定义及其作用。
    - 说明词嵌入如何解决传统词表示方法的局限性。
    - 举例说明一种常见的词嵌入模型及其特点。
2. **多头自注意力（Multi-Head Self-Attention）**：
    - 说明多头自注意力的核心思想
    - 写出缩放点积注意力（Scaled Dot-Product Attention）的计算公式，并解释公式中各参数的含义。

### 小题2：基于NumPy手动实现多头自注意力

要求：使用纯NumPy实现多头自注意力机制，需固定随机种子以保证结果可复现，遵循以下步骤完成代码编写。

1. 基础函数实现：
    - 完善`scaled_dot_product_attention`函数，要求：
        - 输入参数为Q（查询）、K（键）、V（值）和可选的mask
        - 输出为注意力加权后的向量和注意力权重矩阵
2. 多头注意力实现：
    - 完善`multi_head_attention`函数，要求：
        - 输入参数为嵌入维度（embed_size）、头数（num_heads）、输入序列（input）和可选的mask
        - 随机初始化4个线性变换矩阵（Wq、Wk、Wv、Wo）
        - 输出最终注意力向量和注意力权重（可返回任意一个头的权重用于验证）
3. 测试验证：
    - 使用固定随机种子（np.random.seed(114514)）
    - 构造测试输入：batch_size=10，seq_len=20，embed_size=128
    - 调用`multi_head_attention`（num_heads=8），打印输出向量的形状和注意力权重的形状
    - 抽取输出向量中(0,0,0~10)位置的数值进行打印

```python
import numpy as np

np.random.seed(114514)

def scaled_dot_product_attention(Q, K, V, mask=None):

    return output, attention_weights

def multi_head_attention(embed_size, num_heads, input, mask=None):

    return output, weights

if __name__ == "__main__":
  batch_size = 10
  seq_len = 20
	embed_size = 128
	num_heads = 8
	input = np.random.randn(batch_size, seq_len, embed_size) 
	output, weights = multi_head_attention(embed_size, num_heads, input)
	
	print(output.shape, weights.shape)
	print(output[0][0][:10], weights[0][0][0][:10])

```

### 小题3：基于PyTorch实现多头自注意力机制

要求：使用PyTorch框架及其内置模块实现多头自注意力机制

1. 模型实现：
    - 定义一个`MultiHeadAttention`类，继承自`torch.nn.Module`
    - 初始化参数包括：嵌入维度（embed_size）、头数（num_heads）、 dropout概率
    - 在`__init__`方法中：
        - 验证嵌入维度与头数的兼容性
        - 使用`nn.Linear`定义Q、K、V的线性变换层和输出线性层
        - 定义dropout层
    - 类似任务2，实现`scaled_dot_product_attention`方法：
        - 计算自注意力
    - 实现`forward`方法：
        - 输入参数为query、key、value和可选的mask
        - 使用PyTorch自定义实现计算注意力
        - 返回最终输出和注意力权重

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    """基于PyTorch的多头自注意力实现"""
    def __init__(self, embed_size, num_heads, dropout=0.1):
        super().__init__()
        pass
        
		def scaled_dot_product_attention(self, Q, K, V, mask=None):
		
				pass
				
    def forward(self, query, key, value, mask=None):

        pass

# 测试代码
if __name__ == "__main__":
    # 构造测试输入（与任务2保持一致的形状）
    batch_size = 10
    seq_len = 20
    embed_size = 128
    num_heads = 8
    
    input_tensor = torch.randn(batch_size, seq_len, embed_size)
    model = MultiHeadAttention(embed_size, num_heads)

    # 执行自注意力计算（query=key=value）
    output, attn_weights = model(input_tensor, input_tensor, input_tensor)

    print(output.shape, weights.shape)
    print(output[0][0][:10], weights[0][0][0][:10])

```

### 小题4：注意力机制的其他应用（可选）

**视觉领域的注意力机制应用**：

Vision Transformer (ViT) 成功地将自注意力机制应用于计算机视觉任务。请围绕其核心思想，扼要回答以下几个关键点：

- **图像的序列化处理**：
自注意力机制最初用于处理一维序列（如文本）。请说明ViT是如何将二维图像转换为Transformer模型可以处理的一维向量序列的？
- **空间位置信息的编码**：
标准的自注意力机制不包含输入的顺序信息。请说明ViT是如何为图像块（Patches）添加空间位置信息，以弥补这一点的？
- **与CNN的核心区别与优势**：
与经典的卷积神经网络（CNN）相比，ViT所使用的自注意力机制在处理图像时，其最主要的优势是什么

### **相关学习资源**

为了帮助你更好地完成本题并深入理解相关概念，我们推荐以下学习资料：

#### **核心概念**

- **必读论文：《Attention Is All You Need》**
    - **简介**: Transformer和自注意力机制的开山之作，是理解本题所有概念的源头。
    - **资源链接**: https://arxiv.org/abs/1706.03762
- **图解文章：《The Illustrated Transformer》 by Jay Alammar**
    - **简介**: 这篇博客用极其生动和可视化的方式解释了Transformer和自注意力的工作原理，非常适合初学者建立直观理解。
    - **资源链接**: http://jalammar.github.io/illustrated-transformer/
- **图解文章：《The Illustrated Word2vec》 by Jay Alammar**
    - **简介**: 详细解释了Word2Vec的工作原理，有助于深入理解词嵌入。
    - **资源链接**: http://jalammar.github.io/illustrated-word2vec/

#### **扩展应用与优化**

- **视觉Transformer论文：《An Image is Worth 16x16 Words》**
    - **简介**: 视觉Transformer（ViT）的开创性工作，介绍了如何将标准Transformer直接应用于图像分类任务。
    - **资源链接**: https://arxiv.org/abs/2010.11929