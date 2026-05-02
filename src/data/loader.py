"""数据加载与预处理"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.config.settings import DATA_FILE


def load_data(filepath: str = DATA_FILE) -> pd.DataFrame:
    """加载 CSV 并做基础清洗"""
    df = pd.read_csv(filepath)
    df["grades"] = df["grades"].fillna(df["grades"].median())

    # 编码分类变量
    for col, enc_col in [("gender", "gender_enc"),
                          ("gaming_genre", "genre_enc"),
                          ("stress_level", "stress_enc")]:
        df[enc_col] = LabelEncoder().fit_transform(df[col])

    print(f"[数据] 加载完成 -> {df.shape[0]} 行 x {df.shape[1]} 列，缺失值: {df.isnull().sum().sum()}")
    return df


def summary(df: pd.DataFrame) -> dict:
    """返回数据集摘要信息"""
    num_cols = df.select_dtypes(include=[np.number]).columns.drop("student_id").tolist()
    return {
        "n_samples": len(df),
        "n_features": len(num_cols),
        "grade_mean": round(df["grades"].mean(), 2),
        "grade_std": round(df["grades"].std(), 2),
        "grade_min": round(df["grades"].min(), 2),
        "grade_max": round(df["grades"].max(), 2),
        "num_cols": num_cols,
    }
