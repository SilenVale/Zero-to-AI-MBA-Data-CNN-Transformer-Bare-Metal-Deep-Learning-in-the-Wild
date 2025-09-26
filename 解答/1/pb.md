## 问题一与问题二的背景：MBA Admission dataset, Class 2025

### About Dataset

1. Data Source:
Synthetic data generated from the Wharton Class of 2025's statistics.

2. Meta Data:
- application_id: Unique identifier for each application
- gender: Applicant's gender (Male, Female)
- international: International student (TRUE/FALSE)
- gpa: Grade Point Average of the applicant (on 4.0 scale)
- major: Undergraduate major (Business, STEM, Humanities)
- race: Racial background of the applicant (e.g., White, Black, Asian, Hispanic, Other / null: international student)
- gmat: GMAT score of the applicant (800 points)
- work_exp: Number of years of work experience (Year)
- work_industry: Industry of the applicant's previous work experience (e.g., Consulting, - Finance, Technology, etc.)
- admission: Admission status (Admit, Waitlist, Reject)

### Problem description

Your goal is to predict the admission status based on other features. The dataset has already been split into train.csv and test.csv



## 1 数据处理

*出题人：谭博涵*

​	真实世界的数据往往包含缺失值、异常值和一些无法直接用于机器学习模型的特征，数据预处理通常是必不可少的环节。这一题我们希望你利用pandas,numpy,matplotlib,完成以下要求：

### 具体要求

- 给出训练集数值型变量的count、mean、std、min、mid、max的统计特征，给出训练集非数值型变量的count、unique、value的表
- 对缺失值进行合适的处理，要求至少使用两种方法完成缺失值的补充；
- 将分类属性进行OneHot编码，你需要对Gender进行标签编码，对international for MBA进行除所述两个编码外的任意编码，其余需要进行编码的数据采取one-hot编码；
- 对数值属性进行必要的操作，如归一化处理等；
- 可视化分析数据，展示数据分布，发现规律；
- 除此之外，你还可以进行必要的数据探索，如计算相关性等等。

### 提示

参考资料

- （美）麦金尼（McKinney W.）著；唐学韬译. 利用Python进行数据分析 [M]. 北京：机械工业出版社, 2016.01.

- [NumPy官方网站](https://numpy.org)
- 机器学习实战：基于Scikit-Learn和TensorFlow

## 2 分类

*出题人：谢悦晋*

​	在后续的问题中，你可能需要使用各种分类方法解决问题：

### 具体要求

1. 本题需要你分别用线性回归和逻辑回归对该数据集分类，请给出在训练集和测试集上的准确率。
2. 本题需要你用MLP对该数据集分类，请给出在训练集和测试集上的准确率，可以使用的工具库：numpy, scipy, sklearn，你可以直接调用库实现好的模型方法
```python
# hidden_dim
[input_dim, 128], ReLU()
[128, 256], ReLU()
[256, output_dim]

# params
lr = 0.0001
epoch = 50
batch = 64
```
3. 同上，请使用torch库完成上述2.2的任务。为何两个库的结果有所差异？除此之外，你应该会发现测试集和训练集的准确率有很大的差异，尝试解释这种差异的原因
4. 2.2的基础上，解释激活函数的作用，比较没有激活函数、Relu、Sigmoid作为激活函数时的效果
5. 对特征变量进行一定的取舍、分组等操作，是否能提升MLP的性能呢？给出你尝试的过程
6. （选做）给出本道题MLP模型反向传播的公式推导(默认激活函数ReLU)，你可以手写，也可以尝试用LaTeX代码来写。



- 参考资料：李航.统计学习方法[M].北京:清华大学出版社,2019.5.1
