#目标：完成数据预处理和探索性数据分析

#导入库函数
pandas 
处理表格数据  DataFrame（数据框）
• 读取文件：pd.read_csv('文件名.csv')  
• 查看数据：df.head()（前几行）  
• 统计信息：df.describe()（计算均值、标准差等）
• 处理缺失值：df.fillna()（填充空值）
numpy
数学运算和数组操作  数组（array）
• 数学运算：np.mean()（平均值）、np.std()（标准差）  
• 数组操作：np.array()（创建数组）
• 数学函数：np.sqrt()（开方）、np.log()（对数）、np.std()(标准差)
matplotlib.pyplot(plt)
制作各种图表和可视化 
• 直方图：plt.hist()（显示数据分布） 
• 散点图：plt.scatter()（显示两个变量关系）  
• 折线图：plt.plot()（显示趋势变化）  
• 保存图片：plt.savefig()（保存为PNG等格式）   
seaborn(sns)
制作更漂亮、更专业的统计图表
• 热力图：sns.heatmap()（显示相关性） 
• 箱线图：sns.boxplot()（显示数据分布）  
• 小提琴图：sns.violinplot()（更详细的分布）  
os
• 提供与操作系统交互的功能  
• 跨平台兼容（Windows、Mac、Linux）
• 处理文件和目录操作

#数据加载与基本信息查看
df = pd.read_csv()读取数据
df.shape查看行列 [0]行[1]列
df.head()显示前五行
df.dtypes显示每列数据类型
df.info()显示数据的基本信息，包括缺失值情况

#描述性统计分析
numeric_stats = df[numeric_cols].describe()  describe()函数计算数值型变量的统计量 numeric_cols为列表,装列名
包括 count mean std min 25% 50% 75% max
counts = df[col].value_counts(dropna=False)统计各类别频数
索引就是类别名，值是对应频数，并且已经按频数从高到低排好序
最频繁的值: counts.index[0]

#缺失值分析与处理
missing_info = df.isnull().sum()  # isnull()检查缺失值，sum()统计每列缺失值数量
创建数据副本用于处理 df_processed = df.copy()
缺失项处理三方法：
一、将admission列的缺失值填充为'Reject'"
二、众数填充 mode_race = df_processed['race'].mode()[0]  用mode()函数计算众数，从大到小递减
df_processed['race'] = df_processed['race'].fillna(mode_race)  #再用fillna()函数填充缺失值
最后检查：
remaining_missing = df_processed.isnull().sum()
print(remaining_missing[remaining_missing > 0]) if remaining_missing.sum() == 0 print("所有缺失值已处理完成！")

#特征编码
df_encoded['gender'].unique() 会返回这一列里 所有不重复的值（去掉重复后）组成的数组。
标签编码：使用map()函数进行标签编码 gender_mapping = {'Male': 0, 'Female': 1}   字典形式键值对
df_encoded['gender'] = df_encoded['gender'].map(gender_mapping)  替换
二进制编码： 将布尔值转化为整数
df_encoded['international'] = df_encoded['international'].astype(int)
独热编码（One-Hot Encoding）：把一个“类别”变成“只亮一盏灯”的若干个 0/1 开关列，灯亮的位置对应原来的类别,防止出现比较
使用get_dummies()进行OneHot编码：
    dummies = pd.get_dummies(df_encoded[col], prefix=col)  # prefix参数添加前缀
    print(f"OneHot编码后生成 {len(dummies.columns)} 个新列")
删除原列，添加编码后的列：
    df_encoded = df_encoded.drop(col, axis=1)  # drop()函数删除指定列
    df_encoded = pd.concat([df_encoded, dummies], axis=1)  # concat()函数合并数据框

#数据特征标准化处理
df_encoded.columns：获取数据框df_encoded的所有列名列表
Z-score标准化公式：(x - mean) / std
标准化核心目的：让不同特征在同一尺度上。    不同特征的数值范围差异巨大，标准化后公平比较
什么时候需要标准化？  
需要标准化的算法： • KNN (K近邻)  • SVM (支持向量机)  • 神经网络  • K-means聚类  • PCA主成分分析  • 逻辑回归   
不需要标准化的算法： • 决策树  • 随机森林  • XGBoost、LightGBM等树模型

MBA_processed.csv (基础处理数据集)
缺失值处理：
  删除 admission 列的缺失值行
  用众数填充 race 列的缺失值

保持原始数据格式：
  分类变量仍为文本格式 (Male/Female, Business/STEM等)
  数值变量保持原始数值
  布尔变量保持 True/False 格式

MBA_encoded.csv (编码处理数据集)
特征编码：
1. Gender: 标签编码 (Male→0, Female→1)
2. International: 二进制编码 (False→0, True→1)  
3. Major, Race, Work_industry: One-Hot编码
数值特征标准化：
  gpa_standardized, gmat_standardized, work_exp_standardized
  Z-score标准化: (x - mean) / std

#数据可视化分析
画数据图这一块我确实不是很熟悉，因此我尝试调用AI为我画了几个简单的图，并从中学习画图的代码知识，最后自主生成了一些图
我发现中文名称出现在图片中容易报错，因此我决定用英文名称替代
这部分的代码我进行了逐行解释，因此这里不过多赘述
三张图的限制条件分析  
1. 数值变量分布图  
• 只能用于数值型变量（numeric_cols = ['gpa', 'gmat', 'work_exp']）  
• 使用hist()直方图，适合连续变量的分布展示  
• 需要设置合适的bins参数（这里是30）   
2. 分类变量分布图 
• 只能用于分类变量（categorical_cols）  
• 使用bar()条形图，适合离散类别的频数展示  
• 需要先用value_counts()统计频数  
• 对于类别名称过长需要旋转标签（rotation=45）   
3. 录取状态与数值变量关系图 
• 需要目标变量（admission）和数值变量的组合  
• 使用boxplot()箱线图，展示不同组别下数值变量的分布差异  
• 必须有分组变量（by='admission'）  
数据类型判断
├── 数值型变量 → hist() 直方图
├── 分类变量 → bar() 条形图
├── 数值型 + 分组变量 → boxplot() 箱线图
├── 两个数值变量 → scatter() 散点图
└── 相关性矩阵 → heatmap() 热力图
建图流程（总结）
创建子图fig, axes = plt.subplots(2, 2, figsize=(15, 10)) 
设置总标题fig.suptitle('Numeric Variables Distribution', fontsize=16)  
遍历待求列
for i, col in enumerate(numeric_cols):
    row = i // 2  # 计算行位置
    col_pos = i % 2  # 计算列位置
    
    # 绘制直方图
    axes[row, col_pos].hist(df_processed[col], bins=30, alpha=0.7, color='skyblue')  # hist()绘制直方图
    axes[row, col_pos].set_title(f'{col} Distribution')  # set_title()设置子图标题
    axes[row, col_pos].set_xlabel(col)  # set_xlabel()设置x轴标签
    axes[row, col_pos].set_ylabel('Frequency')  # set_ylabel()设置y轴标签
删除多余的子图axes[1, 1].remove()
自动调整子图间距plt.tight_layout() 
savefig()保存图片plt.savefig('1/output/数值变量分布图.png', dpi=300, bbox_inches='tight')  
show()显示图片plt.show()  


数值变量分布图分析（基于完整6194样本）：
**GPA分布特征：**
- 分布形状：近似正态分布，轻微左偏
- 集中区间：3.2-3.4之间（峰值约650频次）
- 分布范围：2.9-3.7之间
- 特点：分布相对紧密且高度集中，说明申请者GPA水平较为接近
- 样本量验证：峰值频次与6194总样本匹配

**GMAT分布特征：**
- 分布形状：接近正态分布，轻微右偏
- 集中区间：650-670之间（双峰分布，各约480频次）
- 分布范围：570-780之间
- 特点：分布范围较广，呈现明显的双峰特征，说明申请者GMAT成绩存在两个集中区间
- 关键洞察：双峰可能反映了不同申请者群体的水平差异

**Work Experience分布特征：**
- 分布形状：明显的右偏分布（典型的偏态分布）
- 主要集中：5年经验处达到最高峰（约2400频次）
- 分布范围：3-7年为主体，1-8年为全范围
- 特点：高度集中在5年，4-6年占绝大多数
- 现实意义：大多数MBA申请者在工作5年左右时选择深造

分类变量分布图分析（基于完整6194样本）：

**Gender Distribution（性别分布）：**
- Male: 约4000人 (64.5%)
- Female: 约2200人 (35.5%)
- 特点：男性申请者明显多于女性，约2:1的比例
- 修正：之前基于1000样本的"性别均衡"判断是错误的

**International Distribution（国际学生分布）：**
- False(本土): 约4400人 (71%)
- True(国际): 约1800人 (29%)
- 特点：本土学生占主导地位，国际学生比例相当可观
- 符合之前分析，体现MBA项目的国际化特色

**Major Distribution（专业背景分布）：**
- Humanities: 约2500人 (40.3%) - 最多
- STEM: 约1900人 (30.7%) - 第二
- Business: 约1800人 (29.0%) - 第三
- 比例约为 4:3:3，人文背景确实是最大群体
- 反映MBA对转专业学生的吸引力

**Race Distribution（种族分布）：**
- White: 约3300人 (53.3%) - 占主导
- Asian: 约1200人 (19.4%) - 第二大群体
- Black: 约900人 (14.5%) - 第三
- Hispanic: 约600人 (9.7%) - 第四
- Other: 约200人 (3.1%) - 最少
- 特点：明显的种族分布不均衡

**Work Industry Distribution（工作行业分布）：**
- 典型的长尾分布，行业集中度高
- Consulting: 约1600人 - 绝对主导行业
- PE/VC: 约900人 - 第二大来源
- Technology: 约700人 - 第三大来源
- 其他行业递减明显，形成典型的帕累托分布
- 前三大行业占总申请者的50%以上
**Admission Distribution（录取状态分布）：**
- Reject(拒绝): 约5200人 (84%) - 绝大多数申请被拒绝
- Admit(录取): 约900人 (14.5%) - 少数被录取  
- Waitlist(候补): 约100人 (1.6%) - 极少数候补
- **视觉冲击**：图中Reject柱的高度远超其他两类，直观显示竞争激烈程度
**数据分析启示（基于完整6194样本）：**
**1. 特征重要性重新评估：**
- **Gender**: 影响可能比预期更大（男女比例2:1，存在明显差异）
- **International**: 可能有一定影响（29% vs 71%的分布）
- **Major**: 预计有较强预测能力（40%:31%:29%的不均衡分布）
- **Race**: 可能有显著影响（种族分布极不均衡）
- **Work_industry**: 预计影响最大（极度长尾分布，前3行业占50%+）

**2. 机器学习建模考虑：**
- 必须使用类别权重或重采样技术
- Waitlist类别样本极少(100个)，可能需要特殊处理
- 特征工程需要考虑行业和种族的合并策略   

录取状态与数值变量关系图分析：（数值变量与录取结果的相关性）
利用了箱线图，column=col：选择要分析的数值变量（gpa、gmat、work_exp）  • by='admission'：按录取状态分组
重要发现（基于三分类分析）：
**GPA分析：**
- Admit组：GPA中位数最高（约3.35），分布集中
- Waitlist组：GPA中位数居中（约3.32），与Admit接近
- Reject组：GPA中位数最低（约3.28），分布更分散

**GMAT分析（最重要的区分因素）：**
- Admit组：GMAT中位数约690，分布集中在670-720
- Waitlist组：GMAT中位数约675，与Admit有一定差距
- Reject组：GMAT中位数约640，明显低于录取组
- GMAT是三个类别区分度最大的特征

**Work Experience分析：**
- 三组差异相对较小，都集中在4-6年
- 工作经验对录取结果影响有限

**结论：** GMAT >> GPA > Work Experience（重要性排序）
建议优先提升GMAT，其次关注GPA

#相关性分析和数据探索

**数值特征相关性分析（基于6194样本）：**

热力图通过corr()函数计算相关矩阵，范围从-1到+1：
```python
numeric_data = df_processed[numeric_cols]
correlation_matrix = numeric_data.corr()  # 计算相关系数矩阵
```

**详细相关性分析：**

**1. GPA与GMAT关系 (r=0.578)：**
- 相关强度：中等偏强正相关
- 修正发现：比之前的0.520更强（基于更大样本）
- 解释：学术能力的一致性 - 好学生在各项学术测试中都表现出色
- 颜色：橙红色，表示明显的正相关关系

**2. GPA与Work Experience关系 (r=0.000)：**
- 相关强度：完全无关（几乎为0）
- 解释：学术能力与工作年限完全独立
- 颜色：灰白色，表示无相关性
- 现实意义：工作经验长短不影响学术表现

**3. GMAT与Work Experience关系 (r=-0.001)：**
- 相关强度：完全无关（接近0）
- 解释：考试能力与工作年限无关
- 颜色：灰白色，表示无相关性
- 现实意义：工作越久不代表GMAT越好或越差

**关键洞察：**

**✅ 多重共线性检查：**
- 最高相关性仅0.578，远低于0.8的多重共线性警戒线
- 说明三个特征相对独立，都应保留在模型中

**✅ 特征互补性：**
- GPA + GMAT：衡量学术能力的两个维度
- Work Experience：提供完全独立的实践能力信息
- 三维评估系统：学术能力(GPA+GMAT) + 实践能力(Work Exp)

**✅ 符合MBA招生理念：**
- 学术能力一致性：GPA和GMAT中等相关符合预期
- 经验独立性：工作能力与考试能力是不同维度
- 多维度评估：MBA需要学术能力+实践经验的综合评估

分类特征的录取率分析（需要基于三分类重新分析）：
现在的真实录取率：
- 总体录取率(Admit): 14.5%
- 候补率(Waitlist): 1.6%  
- 拒绝率(Reject): 83.9%
- 非拒绝率(Admit+Waitlist): 16.1%

专业背景影响需要重新评估，真实录取竞争极其激烈

综上所述，基于真实三分类数据的申请建议：
**GMAT是绝对核心：** 在14.5%的极低录取率下，GMAT是最关键的筛选标准
**GPA保持高标准：** 录取组GPA明显高于拒绝组，必须保持竞争力
**专业背景策略调整：** 需要重新分析各专业在三分类下的真实表现
**竞争认知更新：** 录取率仅14.5%，远比之前以为的90%更加激烈
**候补机会珍贵：** 仅1.6%的候补率，需要特别重视转正策略

