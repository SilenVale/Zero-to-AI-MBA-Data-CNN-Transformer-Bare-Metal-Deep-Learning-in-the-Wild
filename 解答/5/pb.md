## 5 库调用

*出题人：郭际泽*

本题考查你自主学习使用前沿技术的能力。在本题中，**不要求你对使用的算法和技术有任何原理上的了解**，只需正确调用相关的库或 API 完成任务即可。

本题的题目描述较为简略，你需要自行利用搜索、AI 等方式找到所需功能所在的位置。不必害怕题面中陌生的概念，它们并不难理解。

在完成任务的过程中，你可以顺手记录一些对你比较有帮助的网页链接，或者是遇到的报错信息及解决方式。对这一部分的详细程度不作要求，但这能使我们相信你没有用 AI 直接生成整道题的答案。

---

2021 年初，OpenAI 公布了 [CLIP](https://openai.com/index/clip)。这个模型在大量图像-文本对上训练，具有将图像与文本对应起来的能力。这一类模型既能单独用于图像分类等任务，也经常作为多模态 LLM 的组件出现。

### 小题1

部署 [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224)（下文简称 SigLIP）到本地。

运行该仓库 README 中的第一段示例代码，并汇报结果。此外，请简要描述本节中你配置开发环境的过程。

提示：你可能需要 [HF-Mirror](https://hf-mirror.com/)。

### 小题2

在接下来的实验中，我们会使用 [ethz/food101](https://huggingface.co/datasets/ethz/food101)（下文简称 food101）数据集。

使用 SigLIP 的 zero-shot classification 功能在 food101 的验证集上（每类取**前 10 张**图，共 1010 张）测试 top-5 准确率。

提示：数据集的 README 中可以找到标签 ID 与标签文本的对应。

### 小题3

SigLIP 还可以用来生成 embedding。

在 food101 的训练集上选取以下 5 类图片的**前 100 张**，共 500 张：

- `pizza`
- `sushi`
- `hamburger`
- `ice_cream`
- `dumplings`

生成这些图片的 embedding，使用 UMAP 降维到 2 维并绘图展示。

### 小题4

在 SigLIP 生成的 embedding 的基础上，训练一个 linear probing 层实现任务 2 中的食品分类任务。

使用训练集中每类图片的**第 1 张**（共 101 张）进行训练，训练 100 个 epoch。训练过程中建议使用 tensorboard 或类似工具记录 loss 曲线，并在结果中附图展示。

准确率和任务 2 中相比如何？

Bonus: 使用 data augmentation 能否提升准确率？为什么？

提示：学习率是一个重要的超参数，你需要确定其合适的数量级。

### 小题5


调用 Gemini 2.5 Flash 的 API 实现任务 2 中的食品分类任务。准确率和任务 2 中相比如何？

Bonus: 使用异步 IO 以提升 API 调用效率。

提示：你可能需要设计一个 prompt 以便于从 LLM 的回复中提取答案，也可以配合 structured output。API 消耗金钱，请不要过度浪费。具体的api配置如下：

```python
import os

os.environ["OPENAI_API_KEY"]="sk-yxhm7vIgkeffD0FU1bE5F797B654482d94CbB6DbBa556b96"
os.environ["OPENAI_BASE_URL"]="https://api.ai-gaochao.cn/v1"

```