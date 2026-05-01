"""项目全局配置"""

import os

# ── 路径 ──────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
CHARTS_DIR = os.path.join(OUTPUT_DIR, "charts")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
ASSETS_DIR = os.path.join(PROJECT_ROOT, "assets")

DATA_FILE = os.path.join(DATA_DIR, "Gaming_Academic_Performance.csv")
REPORT_FILE = os.path.join(OUTPUT_DIR, "analysis_report.html")

# ── 图表配色 (ECharts 主题色) ─────────────────
COLORS = [
    "#5470c6", "#91cc75", "#fac858", "#ee6666", "#73c0de",
    "#3ba272", "#fc8452", "#9a60b4", "#ea7ccc",
]

# ── 图表尺寸 ─────────────────────────────────
CHART_WIDTH = "100%"
CHART_HEIGHT = "480px"

# ── 建模参数 ─────────────────────────────────
TEST_SIZE = 0.2
RANDOM_STATE = 42
NN_EPOCHS = 500
NN_BATCH_SIZE = 64
NN_LR = 0.001

# ── 特征映射 ─────────────────────────────────
FEATURE_COLS = [
    "age", "gender_enc", "gaming_hours", "study_hours", "sleep_hours",
    "attendance", "genre_enc", "social_activity", "device_usage",
    "reaction_time_ms", "addiction_score", "stress_enc",
]

FEATURE_CN = {
    "age": "年龄",
    "gender_enc": "性别",
    "gaming_hours": "游戏时长",
    "study_hours": "学习时长",
    "sleep_hours": "睡眠时长",
    "attendance": "出勤率",
    "genre_enc": "游戏类型",
    "social_activity": "社交活动",
    "device_usage": "设备使用",
    "reaction_time_ms": "反应时间",
    "addiction_score": "成瘾评分",
    "stress_enc": "压力水平",
}

GENRE_CN = {"FPS": "射击游戏", "Casual": "休闲游戏", "RPG": "角色扮演"}
STRESS_CN = {"Low": "低压", "Medium": "中等压力", "High": "高压"}
GENDER_CN = {"Female": "女性", "Male": "男性"}
