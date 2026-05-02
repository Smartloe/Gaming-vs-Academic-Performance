"""
ECharts 5 图表生成器
- 原生 ECharts（CDN 加载），不依赖 PyEcharts
- 每个图表独立渲染，通过 Jinja2 模板组装成完整 HTML
- 彻底解决标题/图例遮盖问题：grid 留足 top/bottom 间距
- 分 Tab 页展示，避免拥挤
"""

import json, os
import numpy as np
import pandas as pd
from jinja2 import Environment, BaseLoader

from src.config.settings import (
    COLORS, CHART_WIDTH, CHART_HEIGHT,
    FEATURE_CN, GENRE_CN, STRESS_CN, GENDER_CN,
    REPORT_FILE,
)


def _js(data):
    """安全转 JSON 供 JS 使用"""
    return json.dumps(data, ensure_ascii=False)


def _base_grid(top="18%", bottom="12%", left="8%", right="5%"):
    """通用 grid 配置，留足边距防止遮盖"""
    return {
        "top": top, "bottom": bottom, "left": left, "right": right,
        "containLabel": True,
    }


def _title(text, sub=""):
    """统一标题样式"""
    t = {"text": text, "left": "center", "textStyle": {"fontSize": 17, "fontWeight": "bold"}}
    if sub:
        t["subtext"] = sub
        t["subtextStyle"] = {"fontSize": 12, "color": "#888"}
    return t


# =============================================
# Tab 1: 数据概览
# =============================================

def chart_grade_dist(df) -> dict:
    """成绩分布直方图"""
    bins = pd.cut(df["grades"], bins=10)
    dist = bins.value_counts().sort_index()
    labels = [f"{int(iv.left)}-{int(iv.right)}" for iv in dist.index]
    return {
        "title": _title("学业成绩分布", f"样本量 {len(df)} 人"),
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": _base_grid("20%", "14%"),
        "xAxis": {"type": "category", "name": "成绩区间", "data": labels,
                   "axisLabel": {"fontSize": 11}},
        "yAxis": {"type": "value", "name": "人数", "axisLabel": {"fontSize": 11}},
        "series": [{"type": "bar", "data": dist.values.tolist(),
                    "itemStyle": {"color": COLORS[0], "borderRadius": [4, 4, 0, 0]},
                    "label": {"show": True, "position": "top", "fontSize": 11}}],
    }


def chart_age_dist(df) -> dict:
    """年龄分布"""
    ac = df["age"].value_counts().sort_index()
    return {
        "title": _title("年龄分布", "范围 16-24 岁"),
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": _base_grid("20%", "14%"),
        "xAxis": {"type": "category", "name": "年龄", "data": ac.index.astype(str).tolist()},
        "yAxis": {"type": "value", "name": "人数"},
        "series": [{"type": "bar", "data": ac.values.tolist(),
                    "itemStyle": {"color": COLORS[8], "borderRadius": [4, 4, 0, 0]},
                    "label": {"show": True, "position": "top"}}],
    }


def chart_gaming_dist(df) -> dict:
    """游戏时长分布"""
    bins = pd.cut(df["gaming_hours"], bins=10)
    dist = bins.value_counts().sort_index()
    labels = [f"{iv.left:.1f}-{iv.right:.1f}" for iv in dist.index]
    return {
        "title": _title("日均游戏时长分布", "呈现右偏分布"),
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": _base_grid("20%", "18%"),
        "xAxis": {"type": "category", "name": "时长 (小时/天)", "data": labels,
                   "axisLabel": {"rotate": 30, "fontSize": 10}},
        "yAxis": {"type": "value", "name": "人数"},
        "series": [{"type": "bar", "data": dist.values.tolist(),
                    "itemStyle": {"color": COLORS[5], "borderRadius": [4, 4, 0, 0]},
                    "label": {"show": True, "position": "top"}}],
    }


def chart_genre_pie(df) -> dict:
    """游戏类型饼图"""
    gc = df["gaming_genre"].value_counts()
    labels_cn = [GENRE_CN.get(g, g) for g in gc.index]
    data = [{"name": n, "value": int(v)} for n, v in zip(labels_cn, gc.values)]
    return {
        "title": _title("游戏类型分布"),
        "tooltip": {"trigger": "item", "formatter": "{b}: {c}人 ({d}%)"},
        "legend": {"orient": "vertical", "top": "middle", "right": "5%"},
        "series": [{"type": "pie", "radius": ["35%", "68%"], "center": ["40%", "52%"],
                    "data": data,
                    "label": {"formatter": "{b}\n{c}人 ({d}%)", "fontSize": 12},
                    "itemStyle": {"borderRadius": 4, "borderColor": "#fff", "borderWidth": 2}}],
    }


def chart_stress_pie(df) -> dict:
    """压力水平饼图"""
    sc = df["stress_level"].value_counts().reindex(["Low", "Medium", "High"])
    labels_cn = [STRESS_CN[s] for s in sc.index]
    data = [{"name": n, "value": int(v)} for n, v in zip(labels_cn, sc.values)]
    return {
        "title": _title("压力水平分布"),
        "tooltip": {"trigger": "item", "formatter": "{b}: {c}人 ({d}%)"},
        "legend": {"orient": "vertical", "top": "middle", "right": "5%"},
        "series": [{"type": "pie", "radius": ["35%", "68%"], "center": ["40%", "52%"],
                    "data": data,
                    "label": {"formatter": "{b}\n{c}人 ({d}%)", "fontSize": 12},
                    "itemStyle": {"borderRadius": 4, "borderColor": "#fff", "borderWidth": 2}}],
    }


def chart_gender_box(df) -> dict:
    """性别箱线图"""
    data, cats = [], []
    for g in ["Female", "Male"]:
        vals = df[df["gender"] == g]["grades"].tolist()
        cats.append(GENDER_CN[g])
        data.append(vals)
    box_data = []
    for row in data:
        q1, med, q3 = np.percentile(row, [25, 50, 75])
        iqr = q3 - q1
        lo = max(min(row), q1 - 1.5 * iqr)
        hi = min(max(row), q3 + 1.5 * iqr)
        box_data.append([round(lo, 1), round(q1, 1), round(med, 1), round(q3, 1), round(hi, 1)])
    return {
        "title": _title("不同性别成绩分布", "箱线图: 最小值 / Q1 / 中位数 / Q3 / 最大值"),
        "tooltip": {"trigger": "item"},
        "grid": _base_grid("22%", "14%"),
        "xAxis": {"type": "category", "name": "性别", "data": cats},
        "yAxis": {"type": "value", "name": "成绩", "splitLine": {"show": True}},
        "series": [{"type": "boxplot", "data": box_data,
                    "itemStyle": {"color": "#fff", "borderColor": COLORS[0], "borderWidth": 2}}],
    }


# =============================================
# Tab 2: 相关性分析
# =============================================

def chart_corr_heatmap(df) -> dict:
    """相关性热力图"""
    corr_cols = ["gaming_hours", "study_hours", "sleep_hours", "attendance",
                 "social_activity", "device_usage", "reaction_time_ms",
                 "addiction_score", "stress_enc", "grades"]
    _cn_map = {**FEATURE_CN, "grades": "成绩"}
    cn = [_cn_map.get(c, c) for c in corr_cols]
    M = df[corr_cols].corr().round(3).values
    heat = [[i, j, float(M[i][j])] for i in range(len(corr_cols)) for j in range(len(corr_cols))]
    return {
        "title": _title("特征相关性热力图", "红色=正相关  蓝色=负相关"),
        "tooltip": {"trigger": "item"},
        "grid": {"top": "20%", "bottom": "18%", "left": "12%", "right": "8%", "containLabel": True},
        "xAxis": {"type": "category", "data": cn, "axisLabel": {"rotate": 40, "fontSize": 10}},
        "yAxis": {"type": "category", "data": cn, "axisLabel": {"fontSize": 10}},
        "visualMap": {
            "min": -1, "max": 1,
            "range": [-1, 1],
            "inRange": {"color": ["#313695", "#4575b4", "#abd9e9", "#fee090", "#f46d43", "#a50026"]},
            "calculable": True, "orient": "vertical", "right": "2%", "top": "center",
        },
        "series": [{"type": "heatmap", "data": heat,
                    "label": {"show": True, "fontSize": 9, "color": "#333"}}],
    }


def chart_scatter(df, x_col, y_col, x_name, y_name, title, sub, color_idx) -> dict:
    """通用散点图"""
    pts = df[[x_col, y_col]].values.tolist()
    return {
        "title": _title(title, sub),
        "tooltip": {"trigger": "item"},
        "grid": _base_grid("22%", "14%"),
        "xAxis": {"type": "value", "name": x_name, "nameLocation": "middle",
                   "nameGap": 28, "splitLine": {"show": True, "lineStyle": {"type": "dashed"}}},
        "yAxis": {"type": "value", "name": y_name, "nameLocation": "middle",
                   "nameGap": 40, "splitLine": {"show": True, "lineStyle": {"type": "dashed"}}},
        "series": [{"type": "scatter", "data": pts, "symbolSize": 4,
                    "itemStyle": {"color": COLORS[color_idx], "opacity": 0.55}}],
    }


# =============================================
# Tab 3: 分组对比
# =============================================

def chart_genre_bar(df) -> dict:
    """游戏类型平均成绩"""
    gg = df.groupby("gaming_genre")["grades"].mean().round(2)
    cats = [GENRE_CN.get(g, g) for g in gg.index]
    return {
        "title": _title("各游戏类型平均成绩", "ANOVA p=0.759（无显著差异）"),
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": _base_grid("22%", "14%"),
        "xAxis": {"type": "category", "name": "游戏类型", "data": cats},
        "yAxis": {"type": "value", "name": "平均成绩"},
        "series": [{"type": "bar", "data": gg.values.tolist(),
                    "itemStyle": {"color": COLORS[4], "borderRadius": [4, 4, 0, 0]},
                    "label": {"show": True, "position": "top", "fontSize": 13, "fontWeight": "bold"}}],
    }


def chart_stress_bar(df) -> dict:
    """压力水平平均成绩"""
    sg = df.groupby("stress_level")["grades"].mean().reindex(["Low", "Medium", "High"]).round(2)
    cats = [STRESS_CN[s] for s in sg.index]
    return {
        "title": _title("各压力水平平均成绩", "ANOVA p<0.001（差异极其显著）"),
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": _base_grid("22%", "14%"),
        "xAxis": {"type": "category", "name": "压力水平", "data": cats},
        "yAxis": {"type": "value", "name": "平均成绩"},
        "series": [{"type": "bar", "data": sg.values.tolist(),
                    "itemStyle": {"color": COLORS[2], "borderRadius": [4, 4, 0, 0]},
                    "label": {"show": True, "position": "top", "fontSize": 13, "fontWeight": "bold"}}],
    }


# =============================================
# Tab 4: 建模结果
# =============================================

def chart_model_r2(model_results: dict) -> dict:
    """模型 R2 对比"""
    names, scores = [], []
    for k in ["线性回归", "Ridge回归", "随机森林", "梯度提升", "PyTorch NN"]:
        names.append(k)
        scores.append(model_results[k]["r2"])
    return {
        "title": _title("模型 R2 分数对比", "R2 越高表示模型解释力越强"),
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": _base_grid("22%", "14%"),
        "xAxis": {"type": "category", "name": "模型", "data": names,
                   "axisLabel": {"fontSize": 11}},
        "yAxis": {"type": "value", "name": "R2", "min": 0.85, "max": 0.95},
        "series": [{"type": "bar", "data": scores,
                    "itemStyle": {"color": COLORS[0], "borderRadius": [4, 4, 0, 0]},
                    "label": {"show": True, "position": "top", "fontSize": 12,
                              "formatter": "{c}"}}],
    }


def chart_model_mae(model_results: dict) -> dict:
    """模型 MAE 对比"""
    names, scores = [], []
    for k in ["线性回归", "Ridge回归", "随机森林", "梯度提升", "PyTorch NN"]:
        names.append(k)
        scores.append(model_results[k]["mae"])
    return {
        "title": _title("模型 MAE 对比", "MAE 越低表示预测误差越小"),
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": _base_grid("22%", "14%"),
        "xAxis": {"type": "category", "name": "模型", "data": names,
                   "axisLabel": {"fontSize": 11}},
        "yAxis": {"type": "value", "name": "MAE (分)"},
        "series": [{"type": "bar", "data": scores,
                    "itemStyle": {"color": COLORS[3], "borderRadius": [4, 4, 0, 0]},
                    "label": {"show": True, "position": "top", "fontSize": 12}}],
    }


def chart_feature_importance(importances, feature_names) -> dict:
    """特征重要性（横向柱状图）"""
    idx = np.argsort(importances)
    names = [feature_names[i] for i in idx]
    vals = [round(float(importances[i]), 4) for i in idx]
    return {
        "title": _title("特征重要性排序", "随机森林 - 数值越大越重要"),
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"top": "18%", "bottom": "8%", "left": "20%", "right": "8%", "containLabel": True},
        "xAxis": {"type": "value", "name": "重要性得分"},
        "yAxis": {"type": "category", "name": "特征", "data": names,
                   "axisLabel": {"fontSize": 12}},
        "series": [{"type": "bar", "data": vals,
                    "itemStyle": {"color": COLORS[1], "borderRadius": [0, 4, 4, 0]},
                    "label": {"show": True, "position": "right", "fontSize": 11}}],
    }
