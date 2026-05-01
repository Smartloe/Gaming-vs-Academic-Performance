"""统计分析模块：相关性、T检验、ANOVA"""

import numpy as np
import pandas as pd
from scipy import stats


def correlation_with_grades(df: pd.DataFrame) -> list[dict]:
    """Pearson 相关系数，按绝对值降序"""
    num_cols = df.select_dtypes(include=[np.number]).columns.drop("student_id")
    corr = df[num_cols].corr()["grades"].drop("grades")
    rows = []
    for feat, val in corr.items():
        rows.append({"feature": feat, "corr": round(val, 4)})
    rows.sort(key=lambda x: abs(x["corr"]), reverse=True)
    return rows


def ttest_high_low_gaming(df: pd.DataFrame) -> dict:
    """高/低游戏时长的成绩 T 检验"""
    median = df["gaming_hours"].median()
    hi = df[df["gaming_hours"] > median]["grades"]
    lo = df[df["gaming_hours"] <= median]["grades"]
    t, p = stats.ttest_ind(hi, lo)
    return {
        "high_mean": round(hi.mean(), 2),
        "low_mean": round(lo.mean(), 2),
        "t_stat": round(t, 4),
        "p_value": p,
    }


def anova_genre(df: pd.DataFrame) -> dict:
    """游戏类型 → 成绩 ANOVA"""
    groups = [g["grades"].values for _, g in df.groupby("gaming_genre")]
    f, p = stats.f_oneway(*groups)
    detail = df.groupby("gaming_genre")["grades"].agg(["mean", "std", "count"]).round(2)
    return {"f_stat": round(f, 4), "p_value": p, "detail": detail.to_dict()}


def anova_stress(df: pd.DataFrame) -> dict:
    """压力水平 → 成绩 ANOVA"""
    groups = [g["grades"].values for _, g in df.groupby("stress_level")]
    f, p = stats.f_oneway(*groups)
    detail = df.groupby("stress_level")["grades"].agg(["mean", "std", "count"]).round(2)
    return {"f_stat": round(f, 4), "p_value": p, "detail": detail.to_dict()}


def group_stats(df: pd.DataFrame, group_col: str, value_col: str = "grades") -> list[dict]:
    """通用分组统计"""
    g = df.groupby(group_col)[value_col].agg(["mean", "std", "count"]).round(2)
    return [
        {"group": idx, "mean": r["mean"], "std": r["std"], "count": int(r["count"])}
        for idx, r in g.iterrows()
    ]
