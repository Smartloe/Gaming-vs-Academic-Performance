"""
游戏行为与学业表现 - 数据分析主入口
======================================
用法: python main.py
"""

import sys, os, io
if sys.stdout and hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.loader import load_data, summary
from src.analysis.statistics import (
    correlation_with_grades,
    ttest_high_low_gaming,
    anova_genre,
    anova_stress,
)
from src.modeling.trainer import run_all_models
from src.visualization.renderer import render_report


def main():
    print("=" * 60)
    print("[分析] 游戏行为与学业表现 - 综合数据分析")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/4] 加载数据...")
    df = load_data()
    info = summary(df)
    print(f"  样本: {info['n_samples']}  特征: {info['n_features']}"
          f"  成绩: {info['grade_mean']} +/- {info['grade_std']}")

    # 2. 统计分析
    print("\n[2/4] 统计分析...")
    corr = correlation_with_grades(df)
    print("  相关性（前5）:")
    for r in corr[:5]:
        print(f"    {r['feature']:<18} r = {r['corr']:+.4f}")

    tt = ttest_high_low_gaming(df)
    print(f"  T检验: 高游戏组 {tt['high_mean']} vs 低游戏组 {tt['low_mean']}"
          f"  (t={tt['t_stat']}, p={tt['p_value']:.2e})")

    ag = anova_genre(df)
    as_ = anova_stress(df)
    print(f"  ANOVA 游戏类型: F={ag['f_stat']}, p={ag['p_value']:.4f}")
    print(f"  ANOVA 压力水平: F={as_['f_stat']}, p={as_['p_value']:.2e}")

    # 3. 建模
    print("\n[3/4] 训练模型...")
    model_results = run_all_models(df)
    y_test = model_results.pop("_y_test")
    importances = model_results.pop("_rf_importance")
    model_results["_y_test"] = y_test
    model_results["_rf_importance"] = importances

    # 4. 渲染报告
    print("\n[4/4] 生成报告...")
    path = render_report(df, model_results)
    print(f"\n[完成] 分析结束，请在浏览器中打开: {path}")


if __name__ == "__main__":
    main()
