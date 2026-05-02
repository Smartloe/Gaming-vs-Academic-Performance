# 基于 Python 的游戏行为与学业表现数据分析（附完整工程化项目）

> **数据集来源**: Kaggle - Gaming vs Academic Performance
> **技术栈**: Pandas | NumPy | SciPy | Scikit-learn | PyTorch | ECharts
> **项目地址**: [GitHub 仓库链接，可自行替换]

---

## 一、项目背景

游戏已经成为当代大学生日常生活的重要组成部分，但游戏行为对学业表现的影响一直是教育研究领域的重要议题。本文基于 Kaggle 上的开源数据集 "Gaming vs Academic Performance"，使用 Python 数据科学工具链进行完整的探索性分析和预测建模，最终生成了一份可交互的 HTML 分析报告。

**数据集基本信息**:

- 样本量: 8,000 名学生
- 特征数: 14 个（含目标变量 grades）
- 年龄范围: 16-24 岁
- 无缺失值

---

## 二、项目结构

本项目采用工程化目录结构，代码模块化拆分，便于维护和复用:

```
Gaming vs Academic Performance/
├── main.py                      # 主入口，一键运行全流程
├── export_charts.py             # 图表导出为 PNG（博客配图用）
├── requirements.txt             # 依赖管理
├── data/
│   └── Gaming_Academic_Performance.csv
├── src/
│   ├── config/settings.py       # 全局配置（路径、配色、超参数）
│   ├── data/loader.py           # 数据加载与预处理
│   ├── analysis/statistics.py   # 统计分析（相关/T检验/ANOVA）
│   ├── modeling/trainer.py      # 建模训练（LR/RF/GBR/PyTorch）
│   └── visualization/
│       ├── charts.py            # ECharts 5 图表配置生成
│       ├── renderer.py          # Jinja2 模板渲染引擎
│       └── template.html        # HTML 页面模板
└── output/
    ├── analysis_report.html     # 交互式分析报告
    ├── charts/                  # PNG 配图（7张）
    └── models/grade_net.pth     # PyTorch 模型权重
```

**设计思路**:

- `config/` 集中管理所有配置，避免硬编码
- `data/` 负责数据 I/O 和预处理
- `analysis/` 封装统计分析方法
- `modeling/` 统一管理模型训练与评估
- `visualization/` 图表生成与页面渲染分离
- 入口 `main.py` 串联整个流程，一键运行

---

## 三、数据预处理

```python
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# 加载数据
df = pd.read_csv("data/Gaming_Academic_Performance.csv")
df["grades"] = df["grades"].fillna(df["grades"].median())

# 分类变量编码
for col, enc_col in [("gender", "gender_enc"),
                      ("gaming_genre", "genre_enc"),
                      ("stress_level", "stress_enc")]:
    df[enc_col] = LabelEncoder().fit_transform(df[col])
```

对性别、游戏类型、压力水平三个分类变量进行 LabelEncoder 编码，便于后续建模使用。最终数据集包含 8,000 行 x 17 列（含 3 列编码变量），无缺失值。

---

## 四、探索性数据分析

### 4.1 成绩分布

成绩呈近似正态分布，均值约 66 分，标准差约 22 分，大部分学生成绩集中在 45-85 分区间。

![学业成绩分布](output/charts/01_grade_dist.png)

### 4.2 游戏时长分布

游戏时长分布较广，从接近 0 到约 12 小时/天不等，呈现明显的右偏分布，说明少数学生有极高的游戏时长。

![游戏时长分布](output/charts/02_gaming_dist.png)

---

## 五、统计分析

### 5.1 Pearson 相关性分析

计算所有数值特征与成绩 (grades) 的 Pearson 相关系数:

| 特征 | 相关系数 | 解释 |
|------|----------|------|
| study_hours | +0.733 | 强正相关，最强正向因子 |
| gaming_hours | -0.551 | 强负相关，最强负向因子 |
| reaction_time_ms | +0.517 | 中等正相关 |
| addiction_score | -0.495 | 中等负相关 |
| device_usage | -0.468 | 中等负相关 |
| sleep_hours | +0.250 | 弱正相关 |
| attendance | +0.131 | 弱正相关 |

![特征相关性热力图](output/charts/03_corr_heatmap.png)

**结论**: 学习时长是成绩的最强正向预测因子 (r=0.733)，而游戏时长是最强负向预测因子 (r=-0.551)。反应时间与成绩呈正相关，可能反映认知能力的个体差异。年龄、性别、游戏类型与成绩几乎无关。

### 5.2 关键变量散点关系

下图展示了游戏时长、学习时长、成瘾评分与成绩的散点关系，每条散点叠加了线性趋势线:

![散点图组](output/charts/04_scatter_group.png)

可以直观看到: 游戏时长和成瘾评分与成绩呈明显的负向线性趋势，学习时长与成绩呈明显的正向线性趋势。

### 5.3 独立样本 T 检验

以游戏时长中位数为界，将学生分为高游戏组和低游戏组，检验两组成绩差异:

```python
from scipy import stats

median = df["gaming_hours"].median()
high = df[df["gaming_hours"] > median]["grades"]
low = df[df["gaming_hours"] <= median]["grades"]
t_stat, p_value = stats.ttest_ind(high, low)
# 结果: t = -48.96, p < 0.001
```

高游戏组平均成绩 55.41 分，低游戏组 76.94 分，差异极其显著 (p < 0.001)。

### 5.4 单因素方差分析 (ANOVA)

**游戏类型对成绩的影响**:

- F = 0.276, p = 0.759
- 结论: 三种游戏类型（FPS/Casual/RPG）的学生成绩无显著差异

**压力水平对成绩的影响**:

- F = 1454.73, p < 0.001
- 结论: 压力水平对成绩影响极其显著

![分组对比](output/charts/05_group_bars.png)

上图清晰展示了三种游戏类型的平均成绩几乎持平，而低压、中等压力、高压三组呈单调递减趋势。

---

## 六、预测建模

使用 12 个特征训练 5 个回归模型，80/20 划分训练/测试集。

### 6.1 模型对比

![模型性能对比](output/charts/06_model_comparison.png)

| 模型 | R2 Score | MAE |
|------|----------|-----|
| Gradient Boosting | 0.9275 | 4.72 |
| PyTorch Neural Network | 0.9272 | 4.73 |
| Random Forest | 0.9217 | 4.85 |
| Linear Regression | 0.9007 | 5.59 |
| Ridge Regression | 0.9007 | 5.59 |

梯度提升和 PyTorch 神经网络表现最佳，R2 均超过 0.92。集成方法显著优于线性模型，说明特征与成绩之间存在非线性关系。

### 6.2 PyTorch 神经网络架构

```python
import torch.nn as nn

class GradeNet(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 128), nn.ReLU(),
            nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(),
            nn.BatchNorm1d(64), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )
    def forward(self, x):
        return self.net(x)
```

**训练配置**:

- 损失函数: MSELoss
- 优化器: Adam (lr=0.001, weight_decay=1e-4)
- 学习率调度: ReduceLROnPlateau (patience=20, factor=0.5)
- 训练轮数: 500 epochs, batch_size=64
- 正则化: BatchNormalization + Dropout (0.3/0.2)

### 6.3 特征重要性分析

基于 Random Forest 的特征重要性排序:

![特征重要性排序](output/charts/07_feature_importance.png)

1. 学习时长（最重要）
2. 游戏时长
3. 成瘾评分
4. 设备使用时长
5. 反应时间
6. 睡眠时长
7. 出勤率
8. 压力水平
9. 社交活动
10. 年龄
11. 性别
12. 游戏类型（最不重要）

---

## 七、可视化方案

项目采用 **ECharts 5 + Jinja2** 方案生成交互式 HTML 报告，放弃了 PyEcharts，原因如下:

1. **PyEcharts 的局限性**: 标题/图例遮盖问题难以通过参数微调解决，图表间距控制不够灵活
2. **原生 ECharts 5 的优势**: 直接操控 option 对象，grid/top/bottom 参数精确控制布局，CDN 加载无需额外依赖
3. **Jinja2 模板**: 将图表 option 数据注入 HTML 模板，实现图表配置与页面结构的解耦

报告分为 4 个 Tab 页:

- **数据概览**: 成绩分布、游戏时长分布、年龄分布、饼图、箱线图
- **相关性分析**: 热力图 + 5 张散点图
- **分组对比**: 游戏类型/压力水平平均成绩柱状图
- **预测建模**: 模型 R2/MAE 对比 + 特征重要性排序

每个图表配置了独立的 grid 参数，确保标题、图例、坐标轴标签互不遮挡:

```python
def _base_grid(top="18%", bottom="12%", left="8%", right="5%"):
    return {
        "top": top, "bottom": bottom,
        "left": left, "right": right,
        "containLabel": True,
    }
```

最终生成的 `output/analysis_report.html` 可在浏览器中直接打开，所有图表支持鼠标悬停交互、区域缩放等功能。

---

## 八、核心结论

1. **游戏时长是学业成绩最强的负向预测因子** (r=-0.551)，远超其他因素的影响
2. **学习时长是最强的正向预测因子** (r=0.733)
3. **游戏类型不影响成绩** (ANOVA p=0.759)，影响成绩的是游戏时长本身而非游戏类型
4. **压力水平对成绩有极显著影响** (p<0.001)，低压学生成绩显著高于高压学生
5. **集成学习方法** (梯度提升 R2=0.928, 随机森林 R2=0.922) 显著优于线性模型 (R2=0.901)
6. **PyTorch 神经网络** (R2=0.927) 与梯度提升表现相当，验证了深度学习方案的有效性

---

## 九、运行方式

```bash
# 1. 安装依赖
pip install pandas numpy scipy scikit-learn torch jinja2

# 2. 一键运行全流程
python main.py

# 3. 导出博客配图
python export_charts.py

# 4. 在浏览器中查看交互式报告
# 自动输出路径: output/analysis_report.html
```

---

## 十、总结

本项目完整展示了从数据加载、统计分析、预测建模到可视化报告生成的全流程。核心亮点:

- **工程化架构**: config / data / analysis / modeling / visualization 五层模块化设计
- **统计严谨性**: Pearson 相关 + T检验 + ANOVA 三重验证
- **模型多样性**: 线性模型、集成方法、深度学习三类共 5 个模型横向对比
- **可视化质量**: 原生 ECharts 5 + Jinja2，Tab 分页展示 17 张交互式图表，彻底解决遮盖和拥挤问题

项目代码结构清晰，可直接复用于类似的教育数据分析场景。

---

*数据集来源: https://www.kaggle.com/datasets/aiexplorer77/gaming-vs-academic-performance*
