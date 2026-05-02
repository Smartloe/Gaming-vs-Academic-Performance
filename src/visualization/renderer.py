"""
HTML 报告渲染器
- 收集所有图表 option
- 注入 Jinja2 模板
- 输出完整 HTML
"""

import json, os
from datetime import date
from jinja2 import Environment, FileSystemLoader

from src.config.settings import REPORT_FILE, CHART_HEIGHT, FEATURE_COLS, FEATURE_CN
from .charts import *


def _rows(*charts):
    return list(charts)


def render_report(df, model_results: dict):
    """主渲染入口"""

    all_charts = {}

    def add(chart_fn, *args, **kwargs):
        opt = chart_fn(*args, **kwargs)
        cid = f"chart_{len(all_charts)}"
        all_charts[cid] = opt
        return {"id": cid}

    # Tab 1: 数据概览
    c_grade_dist  = add(chart_grade_dist, df)
    c_age_dist    = add(chart_age_dist, df)
    c_gaming_dist = add(chart_gaming_dist, df)
    c_genre_pie   = add(chart_genre_pie, df)
    c_stress_pie  = add(chart_stress_pie, df)
    c_gender_box  = add(chart_gender_box, df)

    # Tab 2: 相关性分析
    c_heatmap   = add(chart_corr_heatmap, df)
    c_sc_gaming = add(chart_scatter, df,
                       "gaming_hours", "grades",
                       "日均游戏时长 (小时)", "成绩",
                       "游戏时长 vs 学业成绩",
                       "Pearson r = -0.551 (强负相关), T检验 p<0.001", 1)
    c_sc_study  = add(chart_scatter, df,
                       "study_hours", "grades",
                       "日均学习时长 (小时)", "成绩",
                       "学习时长 vs 学业成绩",
                       "Pearson r = +0.733 (强正相关), 最强正向因子", 3)
    c_sc_addict = add(chart_scatter, df,
                       "addiction_score", "grades",
                       "成瘾评分", "成绩",
                       "成瘾评分 vs 学业成绩",
                       "Pearson r = -0.495 (中等负相关)", 7)
    c_sc_sleep  = add(chart_scatter, df,
                       "sleep_hours", "grades",
                       "日均睡眠时长 (小时)", "成绩",
                       "睡眠时长 vs 学业成绩",
                       "Pearson r = +0.250 (弱正相关)", 6)
    c_sc_attend = add(chart_scatter, df,
                       "attendance", "grades",
                       "出勤率 (%)", "成绩",
                       "出勤率 vs 学业成绩",
                       "Pearson r = +0.131 (弱正相关)", 0)

    # Tab 3: 分组对比
    c_genre_bar  = add(chart_genre_bar, df)
    c_stress_bar = add(chart_stress_bar, df)

    # Tab 4: 建模结果
    c_model_r2  = add(chart_model_r2, model_results)
    c_model_mae = add(chart_model_mae, model_results)
    importances = model_results["_rf_importance"]
    feat_names  = [FEATURE_CN.get(f, f) for f in FEATURE_COLS]
    c_feat_imp  = add(chart_feature_importance, importances, feat_names)

    # 构建 Tab 结构
    tabs = [
        {
            "id": "overview",
            "label": "数据概览",
            "stats": [
                {"val": f"{len(df):,}", "lbl": "样本量"},
                {"val": f"{df['grades'].mean():.1f}", "lbl": "平均成绩"},
                {"val": f"{df['gaming_hours'].mean():.1f}h", "lbl": "平均游戏时长"},
                {"val": f"{df['study_hours'].mean():.1f}h", "lbl": "平均学习时长"},
            ],
            "insights": [
                {
                    "title": "数据集概况",
                    "bullets": [
                        f"共 <b>{len(df):,}</b> 名学生，年龄 16-24 岁",
                        f"成绩范围 {df['grades'].min():.0f} ~ {df['grades'].max():.0f} 分，均值 {df['grades'].mean():.1f}",
                        f"日均游戏 {df['gaming_hours'].mean():.1f}h，日均学习 {df['study_hours'].mean():.1f}h",
                        "数据无缺失值，质量良好",
                    ],
                },
                {
                    "title": "游戏习惯",
                    "bullets": [
                        "三种游戏类型：射击游戏(FPS)、休闲游戏、角色扮演(RPG)",
                        f"压力水平分布：低压 {(df['stress_level']=='Low').sum()} 人、"
                        f"中等 {(df['stress_level']=='Medium').sum()} 人、"
                        f"高压 {(df['stress_level']=='High').sum()} 人",
                        "游戏时长呈右偏分布，少数学生游戏时间极长",
                    ],
                },
            ],
            "rows": [
                _rows(c_grade_dist),
                _rows(c_gaming_dist, c_age_dist),
                _rows(c_genre_pie, c_stress_pie),
                _rows(c_gender_box),
            ],
        },
        {
            "id": "correlation",
            "label": "相关性分析",
            "insights": [
                {
                    "title": "关键发现",
                    "bullets": [
                        '<span class="tag tag-green">强正相关</span>学习时长 r=+0.733，最强正向因子',
                        '<span class="tag tag-red">强负相关</span>游戏时长 r=-0.551，最强负向因子',
                        '<span class="tag tag-red">负相关</span>成瘾评分 r=-0.495，设备使用 r=-0.468',
                        '<span class="tag tag-yellow">弱相关</span>睡眠 r=+0.250，出勤 r=+0.131',
                        "年龄、性别、游戏类型与成绩几乎无关",
                    ],
                },
                {
                    "title": "统计检验",
                    "bullets": [
                        "T检验：高/低游戏组成绩差异极显著 (p<0.001)",
                        "ANOVA：游戏类型对成绩无影响 (p=0.759)",
                        "ANOVA：压力水平对成绩影响极显著 (p<0.001)",
                        "反应时间与成绩正相关，可能反映认知能力差异",
                    ],
                },
            ],
            "rows": [
                _rows(c_heatmap),
                _rows(c_sc_gaming, c_sc_study),
                _rows(c_sc_addict, c_sc_sleep),
                _rows(c_sc_attend),
            ],
        },
        {
            "id": "comparison",
            "label": "分组对比",
            "insights": [
                {
                    "title": "游戏类型对比",
                    "bullets": [
                        "三种游戏类型的平均成绩差异极小",
                        "ANOVA 检验 p=0.759，无统计学意义",
                        "影响成绩的是游戏时长，而非游戏类型本身",
                        "FPS 玩家略高，但差异不显著",
                    ],
                },
                {
                    "title": "压力水平对比",
                    "bullets": [
                        "低压学生成绩显著高于高压学生",
                        "ANOVA 检验 p<0.001，差异极其显著",
                        "压力管理对学业表现有重要意义",
                        "中等压力组成绩居中，呈单调递减趋势",
                    ],
                },
            ],
            "rows": [
                _rows(c_genre_bar, c_stress_bar),
            ],
        },
        {
            "id": "modeling",
            "label": "预测建模",
            "stats": [
                {"val": f"{max(v['r2'] for k, v in model_results.items() if not k.startswith('_')):.4f}",
                 "lbl": "最佳 R2"},
                {"val": f"{min(v['mae'] for k, v in model_results.items() if not k.startswith('_')):.2f}",
                 "lbl": "最低 MAE"},
                {"val": "5", "lbl": "模型数量"},
                {"val": "12", "lbl": "特征数量"},
            ],
            "insights": [
                {
                    "title": "模型表现",
                    "bullets": [
                        f"梯度提升 R2={model_results['梯度提升']['r2']:.4f}，综合最佳",
                        f"PyTorch NN R2={model_results['PyTorch NN']['r2']:.4f}，深度学习方案",
                        f"随机森林 R2={model_results['随机森林']['r2']:.4f}，集成方法稳健",
                        "线性模型 R2约等于0.90，集成/非线性方法提升至 0.92+",
                        "所有模型 MAE 在 4.7~5.6 分之间，预测精度较高",
                    ],
                },
                {
                    "title": "PyTorch 网络",
                    "bullets": [
                        "架构: 128-64-32, BatchNorm + Dropout 正则化",
                        "优化器: Adam (lr=0.001), 学习率自适应调度",
                        "训练 500 epochs, MSE 损失收敛良好",
                        "特征重要性: 学习时长 > 游戏时长 > 成瘾评分",
                    ],
                },
            ],
            "rows": [
                _rows(c_model_r2, c_model_mae),
                _rows(c_feat_imp),
            ],
        },
    ]

    # 渲染模板
    tpl_dir = os.path.dirname(os.path.abspath(__file__))
    env = Environment(loader=FileSystemLoader(tpl_dir))
    template = env.get_template("template.html")

    html = template.render(
        tabs=tabs,
        chart_configs=json.dumps(all_charts, ensure_ascii=False, default=str),
        chart_height=CHART_HEIGHT,
        n_samples=len(df),
        date=date.today().strftime("%Y-%m-%d"),
    )

    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n[报告] 已保存: {REPORT_FILE}")
    return REPORT_FILE
