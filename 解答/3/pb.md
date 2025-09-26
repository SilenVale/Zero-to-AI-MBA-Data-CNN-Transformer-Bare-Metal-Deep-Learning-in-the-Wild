## 3 CNN

*出题人：赵宗霖*

卷积神经网络（CNN）是深度学习在计算机视觉领域的基石。它通过模仿人类视觉的工作方式，利用卷积层（Conv2d）提取局部特征，池化层（Pooling）进行特征降维和信息筛选，最后通过全连接层（Linear）将特征映射到最终的分类结果。

本次实践中，我们**将用最基础的 Python 库 NumPy** 来亲手实现这些核心组件。你将深入理解数据在网络中是如何流动的（前向传播），以及张量（Tensor）的形状在每一层之后是如何变化的。**本题目虽然每小问看着比较长，但是并不难并且大部分内容为探索性的实验已给出的脚本，仅有部分内容需要补充（**

**题目最后有参考资料以供学习，如果没有基础，我们推荐你先阅读学习资料后再做题，这将对题目有更深刻的理解**


### 小题1: 背景问题

一个最简单的神经网络由线性层构成。但如果仅仅堆叠线性层，我们能否让网络学会识别复杂的非线性图案（比如曲线）？本题将通过构建和对比，让你发掘一个看似微小的改动——引入ReLU激活函数——是如何赋予网络全新的表达能力的。

**任务**：请在下方提供的函数框架中，完成`linear_layer`、 `relu` 和 `flatten` 这三个核心算子的实现。

```python
import numpy as np

def linear_layer(x, w, b):
    pass

def relu(x):
    """
    对输入张量 x 执行元素级的 ReLU (Rectified Linear Unit) 操作。
    公式为: f(x) = max(0, x)
    """
    # ===== 在此实现 =====
    pass

def flatten(x):
    """
    将一个四维张量 (N, C, H, W) 展平为一个二维张量 (N, C*H*W)。
    N 是批量大小，需要保持不变。
    """
    # ===== 在此实现 =====
    pass
```

**探究指引：**

在你完成了上述函数实现后，请按照以下步骤，进行一次对比实验：

1. **创建输入数据**：
首先，定义一个简单的 NumPy 数组作为我们两个微型网络的输入。这个输入代表了一组从负到正的连续值。
`x = np.array([[-2], [-1], [0], [1], [2]])`
2. **设定网络权重**：
   为了保证结果的一致性，我们使用固定的权重和偏置。请定义以下变量：
   `w1, b1 = np.array([[2]]), np.array([-1])`
   
    `w2, b2 = np.array([[-1]]), np.array([0.5])`
   
3. **模拟“纯线性网络 A”**：
计算一个两层线性网络的前向传播结果
4. **模拟“引入非线性的网络 B”**：
在两层线性网络之间插入你实现的 `relu` 函数，并计算其结果。

**分析与思考：**
1. **观察与对比**：对比B中relu前和relu后的值，`relu` 函数具体做了什么？对比A和B的最终输出，它们的输出模式有何根本不同？
2. **总结**：通过本次实验，请用你自己的话讲解，为什么非线性激活函数是构建深度神经网络的**必需品**？
3. **扩展思考**：本题中我们基本没有涉及`Flatten`层，仅将其实现以为后续使用，`Flatten` 层虽然简单，但它在CNN中通常扮演着什么角色？


### 小题2: CNN的背景

**核心困境**：若要用一个全连接层识别图像中的局部特征（如一只猫的耳朵），其“全局连接”的设计会导致两个致命问题：1) 参数量随图像尺寸急剧爆炸；2) 模型不具备平移不变性，即在A位置学会的特征，无法直接用于识别出现在B位置的相同特征。

#### 任务

**思考:**

- **参数灾难**：假设输入一张 `100x100` 的单通道图，一个全连接层需要多少权重才能仅仅让**一个输出神经元**连接到所有输入像素？作为对比，一个 `3x3` 的卷积核总共需要多少个权重参数？

##### **代码实现与引导实验**

**任务**：

1. **实现核心算法**：在下方框架中，完成 `conv2d` 函数的实现。
2. **运行引导实验**：请你查看给出的示例代码，并将其补全，完成以下两个阶段的实验
    - **阶段一**：验证卷积核作为特征检测器的有效性。
    - **阶段二**：通过移动图案，探索卷积操作的“平移不变性”。

```python
import numpy as np

def conv2d(x, w, b, stride=1, padding=0):
    """
    使用循环实现一个朴素的 2D 卷积操作。
    """
    # ===== 在此实现 =====
    pass

if __name__ == "__main__":
    #阶段一: 验证特征检测
    # 1. 定义一个 5x5 的图像，中心有一个“十字”图案
    image_centered = np.array([[
        [0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0]
    ]], dtype=np.float32).reshape(1, 1, 5, 5)

    # 2. 设计一个 3x3 的卷积核，当它滑过输入图像时，如果它对应的图像区域与十字图案完全一致，它计算出的结果应该是最大的。
    
    # 3. 执行卷积，观察输出

    # 阶段二: 平移不变性
    # 1. 创建一个新图像，将“十字”图案向右下方平移一格
    image_centered = np.array([[
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 0]
    ]], dtype=np.float32).reshape(1, 1, 5, 5)
    # 2. 使用完全相同的卷积核进行卷积，并观察输出
```

#### **分析与思考**

请你根据实践结果，用自己的话讲解卷积操作的**局部性**和**平移不变性**

### 小题3: 池化层

**背景问题：**
经过卷积层后，我们得到了包含大量特征信息的特征图。但这些信息可能过于冗余和精细，导致后续计算量巨大，且容易对特征的微小位移过于敏感。池化层如何解决这个问题？

**任务：**

1. **构造数据**：创建一个简单的 `4x4` 特征图，其中包含一个显著的激活模式（可以实现为一个2*2的区域内数值显著高于其他区域）。然后，创建第二个特征图，将同样的激活模式平移1个像素。
2. **代码实现**：完成 `max_pool2d` 函数。
3. **运行实验**：将上述两个特征图分别送入你实现的 `max_pool2d` 函数（使用 `2x2` 窗口，`stride=2`），并仔细对比它们的输出。

**代码实践与探究：**

```python
def max_pool2d(x, kernel_size=2, stride=2):
    # ===== 在此实现 =====
    pass
```

**分析与思考：**

1. **稳健性**：对比两个特征图的输出，这个实验如何证明了最大池化层能提供一定程度的“平移不变性”？
2. **降维与效率**：对比池化前后的特征图尺寸，你认为池化层对整个网络的计算效率有什么好处？
3. **机制对比**：请思考，如果将最大池化其换成“平均池化”（Average Pooling），实验结果会有何不同？在筛选特征方面，最大池化和平均池化各自的倾向是什么？

### 小题4: CNN


**任务**：

1. 回答以下问题：Softmax 函数的输出向量具备什么数学特性？为什么这些特性使它成为多分类问题中理想的输出层激活函数？
2. **实现 `softmax` 函数。**
3. **根据下方的“模型架构”，从零开始编写 `TinyCNN_for_MNIST` 这个类**，包括 `__init__` 构造函数和 `forward` 前向传播方法。
4. 将已提供的mnist数据集`mnist.zip` 解压到目录
5. 利用提供的 MNIST 数据集读取函数，加载 **测试集** 数据，并把其中的**第一张图像**作为输入，送入你亲手实现的模型进行最终验证。

```python
import numpy as np
import gzip
import os

# (在此之前应有已实现的 conv2d, relu, max_pool2d, flatten,linear_layer函数)
# 固定随机种子，保证权重初始化一致
np.random.seed(114514)

def softmax(logits):
    """
    实现Softmax函数。
    """
    # ===== 在此实现 =====
    pass

# --- MNIST 数据集读取函数 ---
def read_images(filename):
    """
    读取MNIST图像文件
    参数:
      filename: MNIST图像文件路径
    返回:
      images: 图像数组列表
    """
    with open(filename, 'rb') as file:
        magic, size, rows, cols = struct.unpack(">IIII", file.read(16))
        if magic != 2051:
            raise ValueError('Magic number mismatch, expected 2051, got {}'.format(magic))
        
        image_data = array("B", file.read())
        
    images = []
    for i in range(size):
        img = np.array(image_data[i * rows * cols:(i + 1) * rows * cols])
        img = img.reshape(rows, cols)
        images.append(img)
    
    return images

# =========================================================
# ===== 任务：请根据下面的规约，在此处实现 TinyCNN_for_MNIST 类 =====
# =========================================================
#
# --- 模型架构规约 ---
# 1. 构造函数 `__init__(self)`:
# 架构固定：Conv(1->4, k=3, stride=1, pad=1) -> ReLU -> MaxPool(2x2, s=2) -> Flatten -> Linear(->10 类)
# 2. 前向传播方法 `forward(self, x)`:
#    - 接收一个形状为 (N, 1, 28, 28) 的张量 x。
#    - 按照以下顺序依次调用你实现的算子：
#      Conv2d -> ReLU -> MaxPool2d -> Flatten -> Linear -> Softmax
#    - 返回最终的 logits (Linear层输出) 和 probs (Softmax层输出)。

class TinyCNN_for_MNIST:
# ===== 在此实现你的类 =====
		pass

# --- 测试脚本 ---
if __name__ == "__main__":
    # 1. 设置 MNIST 测试集文件路径
    # !! 请将此路径修改为你自己的文件路径
    mnist_test_file = './t10k-images-idx3-ubyte.gz'

    if not os.path.exists(mnist_test_file):
        print(f"错误：找不到 MNIST 测试集文件 '{mnist_test_file}'")
    else:
        # 2. 加载所有测试图像
        test_images = read_images(mnist_test_file)
        # 3. 选取第一张图像作为测试输入
        first_test_image = test_images[0]
        # 4. 预处理图像
        input_tensor = (first_test_image.astype(np.float32) / 255.0 - 0.5) * 2.0
        input_tensor = np.expand_dims(input_tensor, axis=(0, 1))
        # 5. 实例化模型并执行前向传播
        model = TinyCNN_for_MNIST()
        logits, probs = model.forward(input_tensor)

        print("Input Tensor Shape:", input_tensor.shape)
        print("Logits shape:", logits.shape, "Probs shape:", probs.shape)
        np.set_printoptions(precision=8, suppress=False)
        print("\nLogits:", logits[0])
        print("Probs:", probs[0])
        print("\nChecksum logits sum:", float(np.sum(logits)))
        print("Checksum probs sum:", float(np.sum(probs)))
```

### 小题5: 对比分析 NumPy 实现与 PyTorch 框架（可选）

本题可以在有余力的情况下完成，但是我们推荐你尝试完成该题目。

恭喜你！至此，你已成功用底层代码构建了一个可工作的 CNN。现在，是时候思考一个更深层次的问题了：“我们为什么要使用 PyTorch 这样的高级框架？” 本挑战旨在通过亲手对比，让你深刻体会工业级框架在功能、性能和开发效率上的巨大优势。

**任务指引：**

1. **构建对等模型**：使用 `torch.nn` 模块，搭建一个与 `TinyCNN_for_MNIST` 结构完全一致的 PyTorch 模型。
2. **迁移相同权重**：将 NumPy 版模型中由 `seed=114514` 生成的 `conv_w`, `conv_b`, `fc_w`, `fc_b` 权重，精确地加载到你的 PyTorch 模型中。
3. **进行推理对比**：使用相同的 MNIST 输入图像，分别通过两个模型进行前向传播，并用 `np.allclose()` 验证 `logits` 输出是否在数值精度上高度一致。
4. **完成分析报告**：基于以上实验，深入回答下列分析性问题。

**分析与思考**

1. **功能性对比** ：除了我们实现的版本，PyTorch 的 `nn.Conv2d` 还提供了哪些我们的 NumPy 版本不具备的进阶功能或参数？
2. **性能对比**：为何 PyTorch 的运算速度会比我们手写的 Python `for` 循环快几个数量级？请从底层实现语言、并行计算策略、以及可能的算法优化等角度进行分析。
3. **核心优势对比** ：在你看来，使用 PyTorch 这类框架相对于从零手写，其最根本、最无法替代的优势是什么？
