"""
游戏行为与学业表现 — 综合数据分析
=====================================
Uses: pandas, numpy, pyecharts, scipy, scikit-learn, PyTorch
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from pyecharts.charts import (
    Bar, Scatter, Boxplot, HeatMap, Pie, Page, Grid
)
from pyecharts import options as pyopts
from pyecharts.commons.utils import JsCode

# ─────────────────────────────────────────────
# 1. 加载与清洗数据
# ─────────────────────────────────────────────
df = pd.read_csv("data/Gaming_Academic_Performance.csv")
df["grades"] = df["grades"].fillna(df["grades"].median())

le_gender = LabelEncoder()
le_genre = LabelEncoder()
le_stress = LabelEncoder()
df["gender_enc"] = le_gender.fit_transform(df["gender"])
df["genre_enc"] = le_genre.fit_transform(df["gaming_genre"])
df["stress_enc"] = le_stress.fit_transform(df["stress_level"])

# ─────────────────────────────────────────────
# 2. 统计分析
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("相关性分析")
print("="*60)
numeric_cols = df.select_dtypes(include=[np.number]).columns.drop("student_id")
correlations = df[numeric_cols].corr()["grades"].sort_values(ascending=False)
print(correlations.to_string())

median_gaming = df["gaming_hours"].median()
high_gaming = df[df["gaming_hours"] > median_gaming]["grades"]
low_gaming = df[df["gaming_hours"] <= median_gaming]["grades"]
t_stat, p_val = stats.ttest_ind(high_gaming, low_gaming)
print(f"\nT检验 (高/低游戏组成绩): t={t_stat:.4f}, p={p_val:.6f}")

genre_groups = [group["grades"].values for _, group in df.groupby("gaming_genre")]
f_stat, p_val_anova = stats.f_oneway(*genre_groups)
print(f"ANOVA (游戏类型): F={f_stat:.4f}, p={p_val_anova:.6f}")

stress_groups = [group["grades"].values for _, group in df.groupby("stress_level")]
f_stat2, p_val_anova2 = stats.f_oneway(*stress_groups)
print(f"ANOVA (压力水平): F={f_stat2:.4f}, p={p_val_anova2:.6f}")

# ─────────────────────────────────────────────
# 3. 可视化 (PyEcharts 中文标题 + 优化排版)
# ─────────────────────────────────────────────

# 统一配色方案
COLORS = ["#5470c6", "#91cc75", "#fac858", "#ee6666", "#73c0de",
          "#3ba272", "#fc8452", "#9a60b4", "#ea7ccc"]

# 全局标题样式
def title_opts(title, subtitle=None, pos_left="center"):
    return pyopts.TitleOpts(
        title=title,
        subtitle=subtitle,
        pos_left=pos_left,
        title_textstyle_opts=pyopts.TextStyleOpts(font_size=18, font_weight="bold"),
        subtitle_textstyle_opts=pyopts.TextStyleOpts(font_size=13, color="#666"),
    )

# ---------- 3.1 成绩分布 ----------
grades_bins = pd.cut(df["grades"], bins=10)
grades_dist = grades_bins.value_counts().sort_index()
grades_labels = [f"{int(interval.left)}-{int(interval.right)}" for interval in grades_dist.index]

bar_grades = (
    Bar(init_opts=pyopts.InitOpts(width="900px", height="500px", theme="macarons"))
    .add_xaxis(grades_labels)
    .add_yaxis("人数", grades_dist.values.tolist(),
               itemstyle_opts=pyopts.ItemStyleOpts(color=COLORS[0]),
               label_opts=pyopts.LabelOpts(is_show=True, position="top"))
    .set_global_opts(
        title_opts("📊 学业成绩分布", "样本量: 8,000 名学生"),
        xaxis_opts=pyopts.AxisOpts(name="成绩区间", axislabel_opts=pyopts.LabelOpts(font_size=12)),
        yaxis_opts=pyopts.AxisOpts(name="人数", axislabel_opts=pyopts.LabelOpts(font_size=12)),
        tooltip_opts=pyopts.TooltipOpts(trigger="axis", axis_pointer_type="shadow"),
        datazoom_opts=[pyopts.DataZoomOpts()],
    )
)

# ---------- 3.2 游戏时长 vs 成绩 ----------
scatter_gaming = df[["gaming_hours", "grades"]].values.tolist()
scatter_g = (
    Scatter(init_opts=pyopts.InitOpts(width="900px", height="500px", theme="macarons"))
    .add_xaxis([d[0] for d in scatter_gaming])
    .add_yaxis(
        "成绩",
        [d[1] for d in scatter_gaming],
        symbol_size=4,
        itemstyle_opts=pyopts.ItemStyleOpts(opacity=0.5, color=COLORS[1]),
    )
    .set_global_opts(
        title_opts("🎮 游戏时长 vs 学业成绩", "相关系数 r = -0.551（强负相关）"),
        xaxis_opts=pyopts.AxisOpts(name="日均游戏时长 (小时)", splitline_opts=pyopts.SplitLineOpts(is_show=True)),
        yaxis_opts=pyopts.AxisOpts(name="成绩", splitline_opts=pyopts.SplitLineOpts(is_show=True)),
        tooltip_opts=pyopts.TooltipOpts(trigger="item"),
        datazoom_opts=[pyopts.DataZoomOpts()],
    )
)

# ---------- 3.3 学习时长 vs 成绩 ----------
scatter_study = df[["study_hours", "grades"]].values.tolist()
scatter_s = (
    Scatter(init_opts=pyopts.InitOpts(width="900px", height="500px", theme="macarons"))
    .add_xaxis([d[0] for d in scatter_study])
    .add_yaxis(
        "成绩",
        [d[1] for d in scatter_study],
        symbol_size=4,
        itemstyle_opts=pyopts.ItemStyleOpts(opacity=0.5, color=COLORS[3]),
    )
    .set_global_opts(
        title_opts("📚 学习时长 vs 学业成绩", "相关系数 r = +0.733（强正相关）"),
        xaxis_opts=pyopts.AxisOpts(name="日均学习时长 (小时)", splitline_opts=pyopts.SplitLineOpts(is_show=True)),
        yaxis_opts=pyopts.AxisOpts(name="成绩", splitline_opts=pyopts.SplitLineOpts(is_show=True)),
        tooltip_opts=pyopts.TooltipOpts(trigger="item"),
        datazoom_opts=[pyopts.DataZoomOpts()],
    )
)

# ---------- 3.4 成瘾评分 vs 成绩 ----------
scatter_addict = df[["addiction_score", "grades"]].values.tolist()
scatter_a = (
    Scatter(init_opts=pyopts.InitOpts(width="900px", height="500px", theme="macarons"))
    .add_xaxis([d[0] for d in scatter_addict])
    .add_yaxis(
        "成绩",
        [d[1] for d in scatter_addict],
        symbol_size=4,
        itemstyle_opts=pyopts.ItemStyleOpts(opacity=0.5, color=COLORS[7]),
    )
    .set_global_opts(
        title_opts("🧠 成瘾评分 vs 学业成绩", "相关系数 r = -0.495（中等负相关）"),
        xaxis_opts=pyopts.AxisOpts(name="成瘾评分", splitline_opts=pyopts.SplitLineOpts(is_show=True)),
        yaxis_opts=pyopts.AxisOpts(name="成绩", splitline_opts=pyopts.SplitLineOpts(is_show=True)),
        tooltip_opts=pyopts.TooltipOpts(trigger="item"),
        datazoom_opts=[pyopts.DataZoomOpts()],
    )
)

# ---------- 3.5 各游戏类型平均成绩 ----------
genre_grades = df.groupby("gaming_genre")["grades"].agg(["mean", "std", "count"]).round(2)
genre_grades = genre_grades.sort_values("mean", ascending=False)
bar_genre = (
    Bar(init_opts=pyopts.InitOpts(width="900px", height="500px", theme="macarons"))
    .add_xaxis(genre_grades.index.tolist())
    .add_yaxis("平均成绩", genre_grades["mean"].tolist(),
               itemstyle_opts=pyopts.ItemStyleOpts(color=COLORS[4]),
               label_opts=pyopts.LabelOpts(is_show=True, position="top", font_size=13))
    .set_global_opts(
        title_opts("🎯 各游戏类型平均成绩", "ANOVA检验: p=0.759（无显著差异）"),
        xaxis_opts=pyopts.AxisOpts(name="游戏类型"),
        yaxis_opts=pyopts.AxisOpts(name="平均成绩"),
        tooltip_opts=pyopts.TooltipOpts(trigger="axis", axis_pointer_type="shadow"),
    )
)

# ---------- 3.6 各压力水平平均成绩 ----------
stress_order = ["Low", "Medium", "High"]
stress_label_map = {"Low": "低压", "Medium": "中等压力", "High": "高压"}
stress_grades = df.groupby("stress_level")["grades"].mean().reindex(stress_order).round(2)
stress_labels_cn = [stress_label_map[s] for s in stress_grades.index.tolist()]

bar_stress = (
    Bar(init_opts=pyopts.InitOpts(width="900px", height="500px", theme="macarons"))
    .add_xaxis(stress_labels_cn)
    .add_yaxis("平均成绩", stress_grades.values.tolist(),
               itemstyle_opts=pyopts.ItemStyleOpts(color=COLORS[2]),
               label_opts=pyopts.LabelOpts(is_show=True, position="top", font_size=13))
    .set_global_opts(
        title_opts("😌 各压力水平平均成绩", "ANOVA检验: p<0.001（差异极其显著）"),
        xaxis_opts=pyopts.AxisOpts(name="压力水平"),
        yaxis_opts=pyopts.AxisOpts(name="平均成绩"),
        tooltip_opts=pyopts.TooltipOpts(trigger="axis", axis_pointer_type="shadow"),
    )
)

# ---------- 3.7 性别成绩箱线图 ----------
gender_order = ["Female", "Male"]
gender_label_map = {"Female": "女性", "Male": "男性"}
box = (
    Boxplot(init_opts=pyopts.InitOpts(width="900px", height="500px", theme="macarons"))
    .add_xaxis([gender_label_map[g] for g in gender_order])
    .add_yaxis(
        "成绩",
        [df[df["gender"] == g]["grades"].tolist() for g in gender_order],
        itemstyle_opts=pyopts.ItemStyleOpts(color=COLORS[0]),
    )
    .set_global_opts(
        title_opts("👤 不同性别成绩分布", "箱线图展示中位数、四分位数与离群值"),
        xaxis_opts=pyopts.AxisOpts(name="性别"),
        yaxis_opts=pyopts.AxisOpts(name="成绩", splitline_opts=pyopts.SplitLineOpts(is_show=True)),
        tooltip_opts=pyopts.TooltipOpts(trigger="item"),
    )
)

# ---------- 3.8 相关性热力图 ----------
corr_cols_cn = {
    "gaming_hours": "游戏时长",
    "study_hours": "学习时长",
    "sleep_hours": "睡眠时长",
    "attendance": "出勤率",
    "social_activity": "社交活动",
    "device_usage": "设备使用",
    "reaction_time_ms": "反应时间",
    "addiction_score": "成瘾评分",
    "stress_enc": "压力水平",
    "grades": "成绩",
}
corr_cols = list(corr_cols_cn.keys())
corr_matrix = df[corr_cols].corr().round(3)
heatmap_data = [
    [i, j, corr_matrix.iloc[i, j]]
    for i in range(len(corr_cols))
    for j in range(len(corr_cols))
]

heatmap = (
    HeatMap(init_opts=pyopts.InitOpts(width="1000px", height="600px", theme="macarons"))
    .add_xaxis([corr_cols_cn[c] for c in corr_cols])
    .add_yaxis(
        "",
        [corr_cols_cn[c] for c in corr_cols],
        heatmap_data,
        label_opts=pyopts.LabelOpts(is_show=True, font_size=10, position="inside",
                                     color="#333", font_weight="bold"),
    )
    .set_global_opts(
        title_opts("🔥 特征相关性热力图", "颜色越红表示正相关越强，越蓝表示负相关越强"),
        visualmap_opts=pyopts.VisualMapOpts(
            min_=-1, max_=1,
            range_color=["#313695", "#4575b4", "#abd9e9", "#fee090", "#f46d43", "#a50026"],
            pos_right="3%",
        ),
        xaxis_opts=pyopts.AxisOpts(axislabel_opts=pyopts.LabelOpts(rotate=45, font_size=11)),
        yaxis_opts=pyopts.AxisOpts(axislabel_opts=pyopts.LabelOpts(font_size=11)),
        tooltip_opts=pyopts.TooltipOpts(),
    )
)

# ---------- 3.9 游戏类型分布饼图 ----------
genre_counts = df["gaming_genre"].value_counts()
genre_label_map = {"FPS": "射击游戏(FPS)", "Casual": "休闲游戏", "RPG": "角色扮演(RPG)"}
genre_labels_cn = [genre_label_map.get(g, g) for g in genre_counts.index.tolist()]

pie_genre = (
    Pie(init_opts=pyopts.InitOpts(width="800px", height="500px", theme="macarons"))
    .add(
        "",
        [list(z) for z in zip(genre_labels_cn, genre_counts.values.tolist())],
        radius=["35%", "70%"],
        label_opts=pyopts.LabelOpts(formatter="{b}\n{c}人 ({d}%)", font_size=13),
    )
    .set_global_opts(
        title_opts("🎮 游戏类型分布"),
        legend_opts=pyopts.LegendOpts(orient="vertical", pos_top="middle", pos_right="2%",
                                       textstyle_opts=pyopts.TextStyleOpts(font_size=12)),
    )
)

# ---------- 3.10 压力水平分布饼图 ----------
stress_counts = df["stress_level"].value_counts().reindex(stress_order)
stress_pie_labels = [stress_label_map[s] for s in stress_counts.index.tolist()]

pie_stress = (
    Pie(init_opts=pyopts.InitOpts(width="800px", height="500px", theme="macarons"))
    .add(
        "",
        [list(z) for z in zip(stress_pie_labels, stress_counts.values.tolist())],
        radius=["35%", "70%"],
        label_opts=pyopts.LabelOpts(formatter="{b}\n{c}人 ({d}%)", font_size=13),
    )
    .set_global_opts(
        title_opts("😰 压力水平分布"),
        legend_opts=pyopts.LegendOpts(orient="vertical", pos_top="middle", pos_right="2%",
                                       textstyle_opts=pyopts.TextStyleOpts(font_size=12)),
    )
)

# ---------- 3.11 游戏时长分布 ----------
gaming_bins = pd.cut(df["gaming_hours"], bins=10)
gaming_dist = gaming_bins.value_counts().sort_index()
gaming_labels = [f"{interval.left:.1f}-{interval.right:.1f}" for interval in gaming_dist.index]

bar_gaming_dist = (
    Bar(init_opts=pyopts.InitOpts(width="900px", height="500px", theme="macarons"))
    .add_xaxis(gaming_labels)
    .add_yaxis("人数", gaming_dist.values.tolist(),
               itemstyle_opts=pyopts.ItemStyleOpts(color=COLORS[5]),
               label_opts=pyopts.LabelOpts(is_show=True, position="top"))
    .set_global_opts(
        title_opts("⏱️ 日均游戏时长分布", "呈现右偏分布，少数学生游戏时间极长"),
        xaxis_opts=pyopts.AxisOpts(name="游戏时长 (小时/天)",
                                    axislabel_opts=pyopts.LabelOpts(rotate=30, font_size=11)),
        yaxis_opts=pyopts.AxisOpts(name="人数"),
        tooltip_opts=pyopts.TooltipOpts(trigger="axis", axis_pointer_type="shadow"),
    )
)

# ---------- 3.12 年龄分布 ----------
age_counts = df["age"].value_counts().sort_index()
bar_age = (
    Bar(init_opts=pyopts.InitOpts(width="900px", height="500px", theme="macarons"))
    .add_xaxis(age_counts.index.astype(str).tolist())
    .add_yaxis("人数", age_counts.values.tolist(),
               itemstyle_opts=pyopts.ItemStyleOpts(color=COLORS[8]),
               label_opts=pyopts.LabelOpts(is_show=True, position="top"))
    .set_global_opts(
        title_opts("🎂 年龄分布", "样本年龄范围: 16-24岁"),
        xaxis_opts=pyopts.AxisOpts(name="年龄"),
        yaxis_opts=pyopts.AxisOpts(name="人数"),
        tooltip_opts=pyopts.TooltipOpts(trigger="axis", axis_pointer_type="shadow"),
    )
)

# ---------- 3.13 睡眠时长 vs 成绩 ----------
scatter_sleep = df[["sleep_hours", "grades"]].values.tolist()
scatter_sl = (
    Scatter(init_opts=pyopts.InitOpts(width="900px", height="500px", theme="macarons"))
    .add_xaxis([d[0] for d in scatter_sleep])
    .add_yaxis(
        "成绩",
        [d[1] for d in scatter_sleep],
        symbol_size=4,
        itemstyle_opts=pyopts.ItemStyleOpts(opacity=0.4, color=COLORS[6]),
    )
    .set_global_opts(
        title_opts("😴 睡眠时长 vs 学业成绩", "相关系数 r = +0.250（弱正相关）"),
        xaxis_opts=pyopts.AxisOpts(name="日均睡眠时长 (小时)", splitline_opts=pyopts.SplitLineOpts(is_show=True)),
        yaxis_opts=pyopts.AxisOpts(name="成绩", splitline_opts=pyopts.SplitLineOpts(is_show=True)),
        tooltip_opts=pyopts.TooltipOpts(trigger="item"),
        datazoom_opts=[pyopts.DataZoomOpts()],
    )
)

# ---------- 3.14 出勤率 vs 成绩 ----------
scatter_attend = df[["attendance", "grades"]].values.tolist()
scatter_at = (
    Scatter(init_opts=pyopts.InitOpts(width="900px", height="500px", theme="macarons"))
    .add_xaxis([d[0] for d in scatter_attend])
    .add_yaxis(
        "成绩",
        [d[1] for d in scatter_attend],
        symbol_size=4,
        itemstyle_opts=pyopts.ItemStyleOpts(opacity=0.4, color=COLORS[0]),
    )
    .set_global_opts(
        title_opts("🏫 出勤率 vs 学业成绩", "相关系数 r = +0.131（弱正相关）"),
        xaxis_opts=pyopts.AxisOpts(name="出勤率 (%)", splitline_opts=pyopts.SplitLineOpts(is_show=True)),
        yaxis_opts=pyopts.AxisOpts(name="成绩", splitline_opts=pyopts.SplitLineOpts(is_show=True)),
        tooltip_opts=pyopts.TooltipOpts(trigger="item"),
        datazoom_opts=[pyopts.DataZoomOpts()],
    )
)

# ─────────────────────────────────────────────
# 4. 预测建模
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("预测建模")
print("="*60)

feature_cols = [
    "age", "gender_enc", "gaming_hours", "study_hours", "sleep_hours",
    "attendance", "genre_enc", "social_activity", "device_usage",
    "reaction_time_ms", "addiction_score", "stress_enc"
]
feature_cols_cn = {
    "age": "年龄", "gender_enc": "性别", "gaming_hours": "游戏时长",
    "study_hours": "学习时长", "sleep_hours": "睡眠时长", "attendance": "出勤率",
    "genre_enc": "游戏类型", "social_activity": "社交活动", "device_usage": "设备使用",
    "reaction_time_ms": "反应时间", "addiction_score": "成瘾评分", "stress_enc": "压力水平",
}

X = df[feature_cols].values
y = df["grades"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 线性回归
lr = LinearRegression()
lr.fit(X_train_s, y_train)
y_pred_lr = lr.predict(X_test_s)
print(f"\n线性回归:    R²={r2_score(y_test, y_pred_lr):.4f}, MAE={mean_absolute_error(y_test, y_pred_lr):.4f}")

# Ridge
ridge = Ridge(alpha=1.0)
ridge.fit(X_train_s, y_train)
y_pred_ridge = ridge.predict(X_test_s)
print(f"Ridge回归:   R²={r2_score(y_test, y_pred_ridge):.4f}, MAE={mean_absolute_error(y_test, y_pred_ridge):.4f}")

# 随机森林
rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print(f"随机森林:    R²={r2_score(y_test, y_pred_rf):.4f}, MAE={mean_absolute_error(y_test, y_pred_rf):.4f}")

# 梯度提升
gb = GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42)
gb.fit(X_train, y_train)
y_pred_gb = gb.predict(X_test)
print(f"梯度提升:    R²={r2_score(y_test, y_pred_gb):.4f}, MAE={mean_absolute_error(y_test, y_pred_gb):.4f}")

# PyTorch 神经网络
print("\n--- PyTorch 神经网络 ---")
X_train_t = torch.FloatTensor(X_train_s)
y_train_t = torch.FloatTensor(y_train).unsqueeze(1)
X_test_t = torch.FloatTensor(X_test_s)
y_test_t = torch.FloatTensor(y_test).unsqueeze(1)

train_ds = TensorDataset(X_train_t, y_train_t)
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)

class GradePredictor(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
    def forward(self, x):
        return self.net(x)

model = GradePredictor(len(feature_cols))
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=20, factor=0.5)

best_loss = float("inf")
for epoch in range(500):
    model.train()
    for xb, yb in train_dl:
        pred = model(xb)
        loss = criterion(pred, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(X_test_t)
        val_loss = criterion(val_pred, y_test_t).item()
    scheduler.step(val_loss)

    if val_loss < best_loss:
        best_loss = val_loss
        torch.save(model.state_dict(), "best_model.pth")

    if (epoch + 1) % 100 == 0:
        print(f"  Epoch {epoch+1}: val_loss={val_loss:.4f}")

model.load_state_dict(torch.load("best_model.pth"))
model.eval()
with torch.no_grad():
    y_pred_nn = model(X_test_t).squeeze().numpy()
print(f"PyTorch NN:  R²={r2_score(y_test, y_pred_nn):.4f}, MAE={mean_absolute_error(y_test, y_pred_nn):.4f}")

# ─────────────────────────────────────────────
# 5. 模型对比与特征重要性图表
# ─────────────────────────────────────────────
model_names_cn = ["线性回归", "Ridge回归", "随机森林", "梯度提升", "PyTorch\n神经网络"]
r2_scores = [
    r2_score(y_test, y_pred_lr),
    r2_score(y_test, y_pred_ridge),
    r2_score(y_test, y_pred_rf),
    r2_score(y_test, y_pred_gb),
    r2_score(y_test, y_pred_nn),
]
mae_scores = [
    mean_absolute_error(y_test, y_pred_lr),
    mean_absolute_error(y_test, y_pred_ridge),
    mean_absolute_error(y_test, y_pred_rf),
    mean_absolute_error(y_test, y_pred_gb),
    mean_absolute_error(y_test, y_pred_nn),
]

bar_r2 = (
    Bar(init_opts=pyopts.InitOpts(width="900px", height="500px", theme="macarons"))
    .add_xaxis(model_names_cn)
    .add_xaxis(model_names_cn)
    .add_yaxis("R² 分数", [round(s, 4) for s in r2_scores],
               itemstyle_opts=pyopts.ItemStyleOpts(color=COLORS[0]),
               label_opts=pyopts.LabelOpts(is_show=True, position="top", font_size=13))
    .set_global_opts(
        title_opts("🏆 模型 R² 分数对比", "R² 越高表示模型解释力越强"),
        xaxis_opts=pyopts.AxisOpts(axislabel_opts=pyopts.LabelOpts(font_size=11)),
        yaxis_opts=pyopts.AxisOpts(name="R² 分数", min_=0.85),
        tooltip_opts=pyopts.TooltipOpts(trigger="axis", axis_pointer_type="shadow"),
    )
)

bar_mae = (
    Bar(init_opts=pyopts.InitOpts(width="900px", height="500px", theme="macarons"))
    .add_xaxis(model_names_cn)
    .add_yaxis("MAE", [round(s, 2) for s in mae_scores],
               itemstyle_opts=pyopts.ItemStyleOpts(color=COLORS[3]),
               label_opts=pyopts.LabelOpts(is_show=True, position="top", font_size=13))
    .set_global_opts(
        title_opts("📉 模型 MAE 对比", "MAE 越低表示预测误差越小"),
        xaxis_opts=pyopts.AxisOpts(axislabel_opts=pyopts.LabelOpts(font_size=11)),
        yaxis_opts=pyopts.AxisOpts(name="平均绝对误差 (分)"),
        tooltip_opts=pyopts.TooltipOpts(trigger="axis", axis_pointer_type="shadow"),
    )
)

# 特征重要性
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]
feat_names_sorted = [feature_cols_cn[feature_cols[i]] for i in indices]
importance_sorted = importances[indices]

bar_importance = (
    Bar(init_opts=pyopts.InitOpts(width="1000px", height="550px", theme="macarons"))
    .add_xaxis(feat_names_sorted)
    .add_yaxis("重要性", [round(f, 4) for f in importance_sorted],
               itemstyle_opts=pyopts.ItemStyleOpts(color=COLORS[1]),
               label_opts=pyopts.LabelOpts(is_show=True, position="right", font_size=12))
    .set_global_opts(
        title_opts("⭐ 特征重要性排序 (随机森林)", "数值越大表示该特征对成绩预测越重要"),
        xaxis_opts=pyopts.AxisOpts(name="重要性得分"),
        yaxis_opts=pyopts.AxisOpts(name="特征"),
        tooltip_opts=pyopts.TooltipOpts(trigger="axis", axis_pointer_type="shadow"),
    )
    .reversal_axis()
)

# ─────────────────────────────────────────────
# 6. 渲染所有图表 (优化排版布局)
# ─────────────────────────────────────────────
page = Page(
    layout=Page.DraggablePageLayout,
    page_title="游戏行为与学业表现 — 数据分析报告",
)
page.add(
    bar_grades,        # 成绩分布
    scatter_g,         # 游戏时长 vs 成绩
    scatter_s,         # 学习时长 vs 成绩
    scatter_a,         # 成瘾评分 vs 成绩
    scatter_sl,        # 睡眠时长 vs 成绩
    scatter_at,        # 出勤率 vs 成绩
    bar_genre,         # 游戏类型平均成绩
    bar_stress,        # 压力水平平均成绩
    box,               # 性别箱线图
    heatmap,           # 相关性热力图
    pie_genre,         # 游戏类型饼图
    pie_stress,        # 压力水平饼图
    bar_gaming_dist,   # 游戏时长分布
    bar_age,           # 年龄分布
    bar_r2,            # 模型 R² 对比
    bar_mae,           # 模型 MAE 对比
    bar_importance,    # 特征重要性
)
page.render("analysis_report.html")
print("\n✅ 交互式报告已保存至 analysis_report.html")