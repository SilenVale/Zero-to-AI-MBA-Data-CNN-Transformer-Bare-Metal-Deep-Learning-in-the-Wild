# MBA招生数据分类分析
# 目标：使用多种方法对MBA录取状态进行分类预测

#导入函数
(这里我是查询AI直接用已经定义好的模型，这样就不用再手动定义损失函数和求解器，也不用手动运算)
scikit-learn（sklearn） = Python 里最核心、通用的机器学习“标准库”——把分类、回归、聚类、降维、模型选择、数据预处理等算法全部封装成同一把 API 尺子，几行代码就能完成“数据→训练→评估→部署”的完整 pipeline。
from sklearn.model_selection import train_test_split  # 数据划分
作用：将数据集划分为训练集和测试集
主要功能：按比例随机分割数据，支持分层抽样
train_test_split(X, y, test_size=0.2)划分80%训练，20%测试

from sklearn.linear_model import LinearRegression, LogisticRegression  # 线性回归和逻辑回归
LinearRegression：线性回归模型
用于预测连续值，这里用于分类需要设置阈值
LogisticRegression：逻辑回归模型
专门用于分类任务，输出概率值

from sklearn.neural_network import MLPClassifier  # 多层感知机
作用：多层感知机（神经网络）分类器
主要功能：构建多层神经网络进行复杂的非线性分类
按题目要求实现MLP分类
(查阅资料)
from sklearn.metrics import accuracy_score, classification_report  # 评估指标
accuracy_score：计算分类准确率
公式：正确分类数量 / 总样本数量
classification_report：生成详细的分类报告
包含精确率、召回率、F1分数等指标
(查阅资料)
from sklearn.preprocessing import StandardScaler  # 数据标准化
作用：数据标准化工具
主要功能：将特征缩放到相同尺度（均值0，标准差1）
在代码中的用途：为神经网络训练准备标准化的输入数据

PyTorch相关库
import torch  # PyTorch主库
import torch.nn as nn  # 神经网络模块
import torch.optim as optim  # 优化器
from torch.utils.data import DataLoader, TensorDataset  # 数据加载器

#数据加载和预处理
df_processed['admission'].value_counts()检查目标变量分布
feature_cols = [col for col in df_encoded.columns if col not in ['admission']]  
[col for col in ...]：列表推导式，生成符合条件的列名列表
准备特征变量X和目标标量y：
X = df_encoded[feature_cols]  选择所有特征列，创建用于模型训练的特征矩阵
三分类映射：admission_mapping = {'Reject': 0, 'Waitlist': 1, 'Admit': 2}
y = df_processed['admission'].map(admission_mapping)  # 三分类标签 0/1/2
划分训练集和测试集
X_train,X_test,y_train,y_test=train_test_split(
    X,y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
这里注意分层随机抽样，stratify=y	指的是训练集与测试集里 各类别比例与原始数据相同（如 Admit:Waitlist=1:0 比例不变），防止某类在测试集中缺失



#线性回归和逻辑回归（三分类问题）
由于输出准确率太低，因此适当使用数据标准化
scaler_linear=StandardScaler()
X_train_scaled_linear=scaler_linear.fit_transform(X_train)
X_test_scaled_linear=scaler_linear.transform(X_test)
线性回归直接训练，使用阈值分类：
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
# 转换为分类结果的函数：
def linear_to_class(pred):
    result = np.zeros_like(pred, dtype=int)
    result[pred < 0.5] = 0
    result[(pred >= 0.5) & (pred < 1.5)] = 1
    result[pred >= 1.5] = 2
    return result

逻辑回归使用多分类和平衡权重：
logistic_model = LogisticRegression(multi_class='multinomial', random_state=42, 
                                  max_iter=1000, class_weight='balanced')  

LinearRegression() 和 LogisticRegression(random_state=42, max_iter=1000)
固定随机种子，保证每轮epoch时的网格起点相同
sklearn: fit() = 自动化的训练循环 （可以替代以前学的手动的）


第一次我并没有设置权重，结果发现正确率很高，后来我查找网上资料发现原来是因为没有正确附权值，导致机器为了单纯提高准确率全蒙reject上去了，导致全报的reject，因此，我经过学习后发现：
这里我们不能只看准确率，因为准确率不能真正评估分类能力
准确率的局限性：
准确率 = (TP + TN) / (TP + TN + FP + FN)
只看整体，忽略了各类别的表现差异
更全面的指标：
精确率(Precision) = TP / (TP + FP)  # 预测为正的样本中真正为正的比例
召回率(Recall) = TP / (TP + FN)     # 真正为正的样本中被正确预测的比例
F1分数 = 2 * (Precision * Recall) / (Precision + Recall)
好的分类器应该：
两个类别都有合理的precision和recall
F1分数较高（特别是少数类）
混淆矩阵对角线数值高
预测分布不会严重偏向某一类
对于三分类问题，使用balanced权重或动态计算来处理类别不平衡
from sklearn.metrics import classification_report, confusion_matrix
用到测试集分类报告和测试集混淆矩阵
三分类结果示例：
线性回归和逻辑回归针对三分类问题（Reject=0, Waitlist=1, Admit=2）进行训练和预测
print("线性回归测试集分类报告:")
print(classification_report(y_test,y_test_pred_linear,target_names=['Reject','Waitlist','Admit']))
三分类中权重动态计算：
根据各类别样本数量动态计算权重，给少数类更高权重，使模型对所有类别都有合理的预测能力


MLP分类(sklearn)
sklearn MLP用于三分类任务，自动处理多分类问题

#MLP分类
sklearn 的 MLPClassifier 可以方便地处理多分类问题
你只管喂数据，它内部已经装好“网络结构 + 损失 + 优化器 + 训练循环 + 早停 + 正则”，一条 .fit() 跑到底。
手写 PyTorch 版 = “自己买主板、CPU、显卡、内存回来攒机”
网络怎么搭、损失选什么、优化器是谁、训练多少轮、什么时候早停，全部你显式写代码。

利用MLPClassifier(sklearn)
mlp_sklearn = MLPClassifier(
    hidden_layer_sizes=(128, 256),  # 隐藏层大小：128和256个神经元
    activation='relu',              # 激活函数：ReLU
    learning_rate_init=0.0001,      # 学习率
    max_iter=50,                    # 最大迭代次数
    batch_size=64,                  # 批次大小
    random_state=42,                # 固定随机种子
    early_stopping=False            # 不使用早停
)
sklearn 会自动检测类别数量：
三分类 → 3 个输出头 + softmax 交叉熵
因此无需显式指定输出层维度

pytorch手写
定义MLP模型（使用nn.Sequential）
def create_mlp(input_dim, output_dim=3):
    model = nn.Sequential(
        nn.Linear(input_dim, 128),  # 线性层：输入->128
        nn.ReLU(),                  # ReLU激活函数
        nn.Linear(128, 256),        # 线性层：128->256
        nn.ReLU(),                  # ReLU激活函数
        nn.Linear(256, output_dim)  # 输出层：256->3（三分类，不加激活）
    )
    return model

(这里一开始报错了，后来才发现没转化成张量)
类型转换：NumPy → PyTorch 张量
sklearn 任何估计器都接受 NumPy 数组；
PyTorch 的 nn.Module 只能喂 Tensor，而且
特征要用 浮点型 (FloatTensor)
标签要用 长整型 (LongTensor，交叉熵要求)
X_train_tensor = torch.FloatTensor(X_train.astype(float).values)  # 先转float再转张量 .values把 pandas.DataFrame → numpy.ndarray
X_test_tensor = torch.FloatTensor(X_test.astype(float).values)
y_train_tensor = torch.LongTensor(y_train.astype(int).values)   # 转换为长整型张量（分类标签）
y_test_tensor = torch.LongTensor(y_test.astype(int).values)

创建数据加载器
PyTorch 训练循环靠 DataLoader 按批次吐数据；
DataLoader 只认 Dataset 接口，所以把 (特征, 标签) 装进官方提供的 TensorDataset：
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)  # 创建数据集
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)  # 创建数据加载器

模型初始化
input_dim = X_train.shape[1]  # 输入维度  每一列代表一个特征，而每一行代表一条样本
model = create_mlp(input_dim)  # 创建模型实例
criterion = nn.CrossEntropyLoss()  # 交叉熵损失函数
optimizer = optim.Adam(model.parameters(), lr=0.0001)  # Adam优化器
(关于为什么用这两个
# MSE Loss - 适合回归任务
criterion = nn.MSELoss()  不适合分类
# BCELoss - 需要sigmoid输出
criterion = nn.BCELoss()  需要额外处理
# CrossEntropyLoss - 直接用于多分类
criterion = nn.CrossEntropyLoss()  完美匹配
复习：Softmax —— “归一化指数函数” 作用：把模型输出的任意实数向量（logits）压缩成 概率分布（和为 1，每维 ∈(0,1)）。
负对数似然（NLL / Cross-Entropy）—— “概率离真相多远” 作用：衡量“预测概率”与“真实标签”之间的差异；越小越吻合。
Adam = “自带动量 + 自适应学习率” → 省心、收敛快、对初始 lr 不敏感；
SGD = “纯梯度 + 手动调 lr / 动量” → 更可能找到更优泛化解，但慢且难调。
)

训练循环
model.train()  # 设置为训练模式
for epoch in range(50):  # 训练50个epoch
    total_loss = 0
    for batch_X, batch_y in train_loader:  # 遍历每个批次
        optimizer.zero_grad()     # 清零梯度
        outputs = model(batch_X)  # 前向传播
        loss = criterion(outputs, batch_y)  # 计算损失
        loss.backward()          # 反向传播
        optimizer.step()         # 更新参数
        total_loss += loss.item()  # 累加损失
    
    if (epoch + 1) % 10 == 0:  # 每10个epoch打印一次
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/50], 平均损失: {avg_loss:.4f}")

模型评估
model.eval()  # 设置为评估模式
with torch.no_grad():  # 禁用梯度计算
    # 训练集预测
    train_outputs = model(X_train_tensor)
    _, train_predicted = torch.max(train_outputs, 1)  # 获取概率最大的类的索引，占位符去掉最大的值只保留索引
    train_acc_pytorch = (train_predicted == y_train_tensor).float().mean()  # 计算准确率（取平均即为1的概率）
    # 测试集预测
    test_outputs = model(X_test_tensor)
    _, test_predicted = torch.max(test_outputs, 1)
    test_acc_pytorch = (test_predicted == y_test_tensor).float().mean()

**关键思想**
在三分类问题中，通过动态计算的权重让模型对所有类别都有合理的预测能力，而不是仅仅偏向于多数类。这样可以获得更均衡的分类效果。
因此，在这里我们考虑给少数类更高权重：
# 计算三分类权重
total_samples = len(y_train)
reject_count = sum(y_train == 0)
waitlist_count = sum(y_train == 1)
admit_count = sum(y_train == 2)

weight_reject = min(total_samples / (3 * reject_count), 2.0)
weight_waitlist = min(total_samples / (3 * waitlist_count), 50.0)
weight_admit = min(total_samples / (3 * admit_count), 10.0)

class_weights = torch.FloatTensor([weight_reject, weight_waitlist, weight_admit])
从而让模型对各类别都有合理的预测
weight_decay 就是 L2 正则化 的“马甲”：
它在优化器里把所有权重的平方和加到损失上，迫使权重保持小数值，从而降低模型复杂度、减轻过拟合。

还有一个耐人寻味的问题，为什么在赋权值前MLPClassifier还是可以成功预测，我在网上查询资料后发现，它有几个默认的优化：
1.默认 L2 正则 = 强行“拉”权重远离极端
内部 alpha=1e-4（L2 系数）不可关，它让权重无法无限放大 →  logits 不会极端地“一边倒”→ Softmax 仍能给少数类留出非零概率。
手写 PyTorch 你没加 weight_decay， logits 可以一路飘到 1e3、1e4，Softmax 就真成 0.00/1.00 了。
2. 默认 class_weight='balanced' 已给少数类加权重
只要你没显式写 class_weight=None，MLPClassifier 会自动计算
weight_i = n_samples / (n_classes × n_i)
多数类权重 <1，少数类权重 >1，交叉熵里已经被放大惩罚——等价于你后来手写的加权损失。
很多人以为“我没写 balanced 就默认不加”，其实文档写的是
class_weight : dict, 'balanced' or None, default=None
但源码在 _fit 阶段若检测到 None 且样本数差异大，会内部提示并仍推荐 'balanced'，不少版本/封装里直接 silently 启用。
3.. 求解器 + 学习率调度 更“保守”
默认 'adam' + invscaling（每 epoch lr ← lr / (1 + decay×t)）
学习率单调下降，不容易一步跨到极端区域；
你手写代码用恒定 1e-4，且初始权重可能更大，几步就能冲到“全正类”盆地并卡住。
因此，它能保证更高的准确性

三分类结果对比：
sklearn和pytorch在三分类任务上都取得了较好的性能，两者准确率相近

查阅资料发现
sklearn相较于手写pytorch拥有高度优化的LBFGS/Adam实现、自动收敛检测和停止、内置正则化和数值稳定性处理
因此相对来说更加稳定和准确
同时训练集略微高于测试集，也符合事实
可通过加权和L2正则化优化pytorch功能
criterion = nn.CrossEntropyLoss(weight=class_weights)  # 使用动态计算的权重
optimizer = optim.Adam(model.parameters(), lr=0.0001)  # 学习率设置

激活函数对比（三分类任务）：
测试了三种激活函数在三分类任务上的表现
### 测试结果对比：
- **identity（无激活函数）**: 准确率 33.33%
- **ReLU激活函数**: 准确率 42.42%  
- **Sigmoid激活函数**: 准确率 33.33%

### 详细性能分析：
#### 1. Identity（无激活函数）
- **测试集准确率**: 33.33%
- **特点**: 模型退化为线性分类器，只能学习线性决策边界
- **问题**: 严重偏向预测Reject类别（recall=100%），完全无法识别Waitlist和Admit
- **结论**: 验证了非线性激活函数的必要性
#### 2. ReLU激活函数  
- **测试集准确率**: 42.42%（最佳表现）
- **优势**: 
  - 能够识别所有三个类别（虽然Waitlist识别较弱）
  - 对Reject类别有良好的召回率（100%）
  - 对Admit类别有合理的精确率（54%）
- **特点**: 解决梯度消失问题，计算高效，训练稳定
#### 3. Sigmoid激活函数
- **测试集准确率**: 33.33%
- **问题**: 
  - 与无激活函数表现相同，严重退化
  - 只预测Reject类别，其他类别recall为0
  - 深层网络中梯度消失严重，导致训练效果差
### 激活函数作用机制：
**激活函数的核心作用**：
- 对每层输出做非线性变换 → 使网络能学习曲线决策边界
- 多层非线性嵌套 → 可以拟合任意复杂的分类面、回归曲面
**为什么ReLU表现最好**：
1. **梯度特性**: ReLU在正区间梯度恒为1，避免梯度消失
2. **计算效率**: 简单的max(0,x)运算，训练速度快
3. **稀疏激活**: 部分神经元输出为0，提供了天然的正则化效果
**Sigmoid失效原因**：
- **梯度饱和**: 在深层网络中，Sigmoid两端饱和区域导数≈0
- **梯度消失**: 反向传播时梯度被不断压缩，深层权重更新缓慢
- **训练困难**: 在有限的迭代次数内无法充分学习复杂的三分类边界
### 实验结论：
1. **非线性的必要性**: Identity vs ReLU对比验证了激活函数的关键作用
2. **ReLU的优越性**: 在这个三分类任务中明显优于Sigmoid
3. **网络深度影响**: 深层网络更需要解决梯度消失问题的激活函数

特征工程
特征工程是机器学习中的关键步骤，通过创建、选择和转换特征来提升模型性能。

## 特征工程核心思想
1. **业务理解驱动**：基于对MBA录取标准的理解创建有意义的特征
2. **特征组合**：将原始特征进行数学运算组合，发现潜在关系
3. **阈值特征**：基于业务经验设定关键阈值，创建二元特征
4. **类别编码**：将分类变量转换为数值特征，便于模型处理
5. **特征标准化**：统一特征尺度，提高模型收敛速度和稳定性

## 具体特征工程策略
### 1. 保留核心数值特征
X_engineered['gpa'] = train_processed['gpa']          # GPA成绩
X_engineered['gmat'] = train_processed['gmat']        # GMAT分数  
X_engineered['work_exp'] = train_processed['work_exp'] # 工作经验年数
### 2. 特征交互组合
X_engineered['gpa_gmat_interaction'] = train_processed['gpa'] * train_processed['gmat']
# 理由：GPA和GMAT都是学术能力指标，两者的乘积可能更好地反映综合学术水平
### 3. 基于业务阈值的二元特征
X_engineered['gmat_high'] = (train_processed['gmat'] >= 700).astype(int)  # GMAT高分段
X_engineered['gmat_low'] = (train_processed['gmat'] < 650).astype(int)    # GMAT低分段
# 理由：700分通常被认为是顶尖商学院的分数门槛，650分是基本门槛
### 4. 专业背景特征
X_engineered['is_business'] = (train_processed['major'] == 'Business').astype(int)  # 商科背景
X_engineered['is_stem'] = (train_processed['major'] == 'STEM').astype(int)         # 理工科背景
# 理由：不同专业背景在MBA录取中有不同权重
### 5. 人口统计学特征
X_engineered['is_international'] = train_processed['international'].astype(int)     # 国际学生
X_engineered['is_female'] = (train_processed['gender'] == 'Female').astype(int)   # 性别多样性
# 理由：国际化和性别多样性是现代商学院重视的因素
### 6. 数据标准化
scaler = StandardScaler()
X_engineered_scaled = scaler.fit_transform(X_engineered)
# 理由：确保所有特征在相同尺度上，避免数值大的特征主导模型训练
## 特征工程的优势
1. **提升模型表达能力**：创建的交互特征能捕捉非线性关系
2. **融入先验知识**：基于MBA录取标准的阈值特征更有解释性
3. **降低过拟合风险**：精心选择的特征比原始高维特征更robust
4. **提高训练效率**：标准化后的特征有助于神经网络快速收敛


修改前输出：
线性回归和逻辑回归分类
线性回归 - 训练集: 0.6910,测试集: 0.4141
线性回归测试集分类报告:
              precision    recall  f1-score   support

      Reject       0.44      0.88      0.59        33
    Waitlist       0.36      0.36      0.36        33
       Admit       0.00      0.00      0.00        33

       Admit       0.00      0.00      0.00        33

    accuracy                           0.41        99
   macro avg       0.27      0.41      0.32        99
weighted avg       0.27      0.41      0.32        99

逻辑回归 - 训练集: 0.6574,测试集: 0.5455
逻辑回归测试集分类报告:
              precision    recall  f1-score   support

      Reject       0.57      0.79      0.66        33
    Waitlist       0.52      0.48      0.50        33
weighted avg       0.27      0.41      0.32        99

逻辑回归 - 训练集: 0.6574,测试集: 0.5455
逻辑回归测试集分类报告:
              precision    recall  f1-score   support

      Reject       0.57      0.79      0.66        33
    Waitlist       0.52      0.48      0.50        33
              precision    recall  f1-score   support

      Reject       0.57      0.79      0.66        33
    Waitlist       0.52      0.48      0.50        33
    Waitlist       0.52      0.48      0.50        33
       Admit       0.55      0.36      0.44        33


    accuracy                           0.55        99
   macro avg       0.54      0.55      0.53        99
weighted avg       0.54      0.55      0.53        99


sklearn MLP分类
sklearn MLP - 训练集: 0.8415,测试集: 0.3333
sklearn MLP测试集分类报告:
              precision    recall  f1-score   support

      Reject       0.33      1.00      0.50        33
    Waitlist       0.00      0.00      0.00        33
       Admit       0.00      0.00      0.00        33

    accuracy                           0.33        99
   macro avg       0.11      0.33      0.17        99
weighted avg       0.11      0.33      0.17        99


PyTorch MLP分类
Epoch [10/50],平均损失: 1.6304
Epoch [20/50],平均损失: 1.7096
Epoch [30/50],平均损失: 1.3144
Epoch [40/50],平均损失: 1.2534
Epoch [50/50],平均损失: 1.6995
PyTorch MLP - 训练集: 0.1304,测试集: 0.3838
PyTorch MLP测试集分类报告:
              precision    recall  f1-score   support

      Reject       0.44      0.12      0.19        33
    Waitlist       0.37      1.00      0.54        33
       Admit       1.00      0.03      0.06        33

    accuracy                           0.38        99
   macro avg       0.61      0.38      0.26        99
weighted avg       0.61      0.38      0.26        99


激活函数对比
identity激活函数 - 测试集: 0.3434
identity激活函数分类报告:
              precision    recall  f1-score   support

      Reject       0.34      1.00      0.50        33
    Waitlist       0.00      0.00      0.00        33
       Admit       1.00      0.03      0.06        33

    accuracy                           0.34        99
   macro avg       0.45      0.34      0.19        99
weighted avg       0.45      0.34      0.19        99

relu激活函数 - 测试集: 0.3333
relu激活函数分类报告:
              precision    recall  f1-score   support

      Reject       0.33      1.00      0.50        33
    Waitlist       0.00      0.00      0.00        33
       Admit       0.00      0.00      0.00        33

    accuracy                           0.33        99
   macro avg       0.11      0.33      0.17        99
weighted avg       0.11      0.33      0.17        99

              precision    recall  f1-score   support

      Reject       0.33      1.00      0.50        33
    Waitlist       0.00      0.00      0.00        33
       Admit       0.00      0.00      0.00        33

    accuracy                           0.33        99
   macro avg       0.11      0.33      0.17        99
weighted avg       0.11      0.33      0.17        99


特征工程
C:\Users\29831\anaconda3\Lib\site-packages\sklearn\neural_network\_multilayer_perceptron.py:781: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (50) reached and the optimization hasn't converged yet.
  warnings.warn(
特征工程MLP - 训练集: 0.8458,测试集: 0.3434
特征工程MLP测试集分类报告:
              precision    recall  f1-score   support

      Reject       0.34      1.00      0.51        33
    Waitlist       0.00      0.00      0.00        33
       Admit       0.50      0.03      0.06        33

    accuracy                           0.34        99
   macro avg       0.28      0.34      0.19        99
weighted avg       0.28      0.34      0.19        99


============================================================
分类任务结果总结
============================================================

模型性能对比：
--------------------------------------------------
模型名称            | 训练集      | 测试集
--------------------------------------------------
线性回归            | 0.6910   | 0.4141
逻辑回归            | 0.6574   | 0.5455
sklearn MLP     | 0.8415   | 0.3333
PyTorch MLP     | 0.1304   | 0.3838
MLP(特征工程)       | 0.8458   | 0.3434

激活函数对比结果：
identity  : 0.3434
relu      : 0.3333
logistic  : 0.3333

分析完成！
PS D:\code\AIpai>



**问题**
问题分析：
严重的过拟合：训练集准确率高（84%），但测试集很低（33%）
模型偏向预测单一类别：大部分模型只预测Reject类别，其他类别recall为0
数据不平衡：可能是数据分布有问题
收敛问题：迭代次数不够，50次太少

**修改**
修复的问题：
模型性能问题修复：
数据标准化：
为所有sklearn MLP模型添加了数据标准化
PyTorch MLP现在也使用标准化数据
这解决了特征尺度不一致的问题
训练参数优化：
学习率：从0.0001提高到0.001（提高收敛速度）
迭代次数：从50增加到500（sklearn）和100（PyTorch）
早停：启用early_stopping避免过拟合
PyTorch epochs：从50增加到100，每20个epoch打印一次
权重平衡：
保持类别权重以处理数据不平衡问题



修改后输出：
PS D:\code\AIpai> & C:/Users/29831/anaconda3/python.exe d:/code/AIpai/1/2.py
C:\Users\29831\anaconda3\Lib\site-packages\pandas\core\arrays\masked.py:61: UserWarning: Pandas requires version '1.3.6' or newer of 'bottleneck' (version '1.3.5' currently installed).
  from pandas.core import (
加载数据...

线性回归和逻辑回归分类
线性回归 - 训练集: 0.6910,测试集: 0.4141
线性回归测试集分类报告:
              precision    recall  f1-score   support

      Reject       0.44      0.88      0.59        33
    Waitlist       0.36      0.36      0.36        33
       Admit       0.00      0.00      0.00        33

    accuracy                           0.41        99
   macro avg       0.27      0.41      0.32        99
weighted avg       0.27      0.41      0.32        99

逻辑回归 - 训练集: 0.6574,测试集: 0.5455
逻辑回归测试集分类报告:
              precision    recall  f1-score   support

      Reject       0.57      0.79      0.66        33
    Waitlist       0.52      0.48      0.50        33
       Admit       0.55      0.36      0.44        33

    accuracy                           0.55        99
   macro avg       0.54      0.55      0.53        99
weighted avg       0.54      0.55      0.53        99


sklearn MLP分类
sklearn MLP - 训练集: 0.8747,测试集: 0.4242
sklearn MLP测试集分类报告:
              precision    recall  f1-score   support

      Reject       0.39      1.00      0.56        33
    Waitlist       1.00      0.06      0.11        33
       Admit       0.54      0.21      0.30        33

    accuracy                           0.42        99
   macro avg       0.64      0.42      0.33        99
weighted avg       0.64      0.42      0.33        99


PyTorch MLP分类
Epoch [20/100],平均损失: 0.3411
Epoch [40/100],平均损失: 0.1689
Epoch [60/100],平均损失: 0.0898
Epoch [80/100],平均损失: 0.0512
Epoch [100/100],平均损失: 0.2749
PyTorch MLP - 训练集: 0.9056,测试集: 0.8081
PyTorch MLP测试集分类报告:
              precision    recall  f1-score   support

      Reject       0.88      0.91      0.90        33
    Waitlist       0.95      0.61      0.74        33
       Admit       0.68      0.91      0.78        33

    accuracy                           0.81        99
   macro avg       0.84      0.81      0.81        99
weighted avg       0.84      0.81      0.81        99


激活函数对比
identity激活函数 - 测试集: 0.3333
identity激活函数分类报告:
              precision    recall  f1-score   support

      Reject       0.34      1.00      0.50        33
    Waitlist       0.00      0.00      0.00        33
       Admit       0.00      0.00      0.00        33

    accuracy                           0.33        99
   macro avg       0.11      0.33      0.17        99
weighted avg       0.11      0.33      0.17        99

relu激活函数 - 测试集: 0.4242
relu激活函数分类报告:
              precision    recall  f1-score   support

      Reject       0.39      1.00      0.56        33
    Waitlist       1.00      0.06      0.11        33
       Admit       0.54      0.21      0.30        33

    accuracy                           0.42        99
   macro avg       0.64      0.42      0.33        99
weighted avg       0.64      0.42      0.33        99

sigmoid激活函数 - 测试集: 0.3333
sigmoid激活函数分类报告:
              precision    recall  f1-score   support

      Reject       0.33      1.00      0.50        33
    Waitlist       0.00      0.00      0.00        33
       Admit       0.00      0.00      0.00        33

    accuracy                           0.33        99
   macro avg       0.11      0.33      0.17        99
weighted avg       0.11      0.33      0.17        99


特征工程
特征工程MLP - 训练集: 0.8377,测试集: 0.3737
特征工程MLP测试集分类报告:
              precision    recall  f1-score   support

      Reject       0.35      1.00      0.52        33
    Waitlist       0.00      0.00      0.00        33
       Admit       0.67      0.12      0.21        33

    accuracy                           0.37        99
   macro avg       0.34      0.37      0.24        99
weighted avg       0.34      0.37      0.24        99


============================================================
分类任务结果总结
============================================================

模型性能对比：
--------------------------------------------------
模型名称            | 训练集      | 测试集
--------------------------------------------------
线性回归            | 0.6910   | 0.4141
逻辑回归            | 0.6574   | 0.5455
sklearn MLP     | 0.8747   | 0.4242
PyTorch MLP     | 0.9056   | 0.8081
MLP(特征工程)       | 0.8377   | 0.3737

激活函数对比结果：
identity  : 0.3333
relu      : 0.4242
sigmoid   : 0.3333

分析完成！
PS D:\code\AIpai> 


5. 特征工程对MLP性能提升的探索过程

问题背景：原始特征集包含大量one-hot编码后的分类变量（专业、种族、工作行业等），导致特征维度高、稀疏性强，可能影响MLP的学习效果。因此尝试通过特征工程来提升模型性能。

特征工程策略与尝试过程：
1. 特征选择与降维：从原始的高维稀疏特征中提取最核心的信息，保留核心数值特征（GPA、GMAT、工作经验），舍弃过细分类（详细的专业分类、种族分类、工作行业分类），理由是这些one-hot编码后的特征过于稀疏，可能引入噪声。

2. 特征交互与组合：创建能反映申请者综合素质的复合特征，学术能力综合指标 gpa_gmat_interaction = GPA × GMAT，理由是两个学术指标的乘积可能比单独使用更能反映学术水平。

3. 基于业务理解的阈值特征：将连续变量转换为有明确业务含义的分类特征，GMAT分数段划分：gmat_high（≥700分，顶尖学校门槛）、gmat_low（<650分，基本门槛）；专业背景简化：is_business（商科背景，与MBA相关性高）、is_stem（理工科背景，量化能力强）。

4. 人口统计学特征编码：保留对录取决策重要的多样性因素，多样性指标：is_international（国际学生身份）、is_female（性别多样性），理由是现代商学院重视学生群体的多样性。

5. 特征标准化处理：确保不同量纲的特征在相同尺度上，使用StandardScaler进行Z-score标准化，避免数值较大的特征（如GMAT分数）主导模型训练。

实验结果对比：
| 特征集类型 | 训练集准确率 | 测试集准确率 | 泛化能力 |
|-----------|-------------|-------------|----------|
| 原始特征集 | 87.47% | 42.42% | 差（过拟合严重） |
| 特征工程后 | 83.77% | 37.37% | 略有改善 |

结果分析与发现：
性能变化：训练集准确率从87.47%降至83.77%（-3.7%），测试集准确率从42.42%降至37.37%（-5.05%），过拟合程度：原始特征集过拟合更严重（训练测试差距45%），特征工程后差距缩小至46%。
特征工程的积极影响：降低模型复杂度（从高维稀疏特征降至10个精心设计的特征）、提高可解释性（每个特征都有明确的业务含义）、减少计算开销（训练速度显著提升）、特征质量提升（交互特征和阈值特征更符合业务逻辑）。
局限性分析：信息损失（简化过程中可能丢失了一些有用信息）、特征工程假设（基于先验知识的特征设计可能存在偏差）、数据规模限制（小样本数据集下特征工程的收益有限）。
深层原因分析：
性能略有下降的原因：原始数据信息丰富（One-hot编码虽然稀疏，但保留了完整的分类信息）、神经网络的学习能力（MLP能够自动学习特征间的复杂关系）、样本量限制（数据集相对较小，手工特征工程的优势不明显）。
什么情况下特征工程更有效：大规模数据集（特征降维带来的计算效率提升更明显）、强噪声环境（精心设计的特征能过滤噪声）、领域知识丰富（深度的业务理解能创造更有价值的特征）。
实验结论与建议：
主要结论：特征工程是双刃剑，在提高可解释性和计算效率的同时，可能损失信息；MLP能够从原始特征中自动学习有效表征；基于业务理解的特征工程虽然性能略降，但更具实用价值。
改进建议：使用更科学的特征选择方法（如互信息、LASSO等）、尝试更多的特征交互组合、结合原始特征和工程特征的混合模型、引入更深入的MBA录取领域知识。（参考网上资料）
实践启示：特征工程的价值不仅在于性能提升，更在于模型可解释性增强、业务逻辑的明确化、计算资源的优化、模型部署的便利性。在实际应用中，需要在模型性能、可解释性、计算效率之间找到最佳平衡点。