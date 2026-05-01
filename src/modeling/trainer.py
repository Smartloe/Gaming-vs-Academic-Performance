"""建模 + PyTorch 训练"""

import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

from src.config.settings import (
    FEATURE_COLS, TEST_SIZE, RANDOM_STATE,
    NN_EPOCHS, NN_BATCH_SIZE, NN_LR, MODELS_DIR,
)


# ── 网络结构 ──────────────────────────────────
class GradeNet(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )
    def forward(self, x):
        return self.net(x)


def _train_nn(X_train, y_train, X_test, y_test):
    Xt = torch.FloatTensor(X_train)
    yt = torch.FloatTensor(y_train).unsqueeze(1)
    Xv = torch.FloatTensor(X_test)
    yv = torch.FloatTensor(y_test).unsqueeze(1)

    dl = DataLoader(TensorDataset(Xt, yt), batch_size=NN_BATCH_SIZE, shuffle=True)
    model = GradeNet(X_train.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=NN_LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=20, factor=0.5)

    best_loss, best_state = float("inf"), None
    for epoch in range(NN_EPOCHS):
        model.train()
        for xb, yb in dl:
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            vl = criterion(model(Xv), yv).item()
        scheduler.step(vl)
        if vl < best_loss:
            best_loss, best_state = vl, model.state_dict().copy()

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(Xv).squeeze().numpy()
    return model, pred


# ── 主入口 ────────────────────────────────────
def run_all_models(df) -> dict:
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df["grades"].values.astype(np.float32)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    sc = StandardScaler()
    X_tr_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)

    results = {}

    for name, model in [
        ("线性回归", LinearRegression()),
        ("Ridge回归", Ridge(alpha=1.0)),
        ("随机森林", RandomForestRegressor(200, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1)),
        ("梯度提升", GradientBoostingRegressor(200, max_depth=5, lr=0.1, random_state=RANDOM_STATE)),
    ]:
        model.fit(X_tr_s if name in ("线性回归", "Ridge回归") else X_tr, y_tr)
        pred = model.predict(X_te_s if name in ("线性回归", "Ridge回归") else X_te)
        results[name] = {
            "r2": round(r2_score(y_te, pred), 4),
            "mae": round(mean_absolute_error(y_te, pred), 4),
            "pred": pred,
        }
        print(f"  {name:　<6}  R²={results[name]['r2']:.4f}  MAE={results[name]['mae']:.4f}")

    # PyTorch
    print("  PyTorch 神经网络训练中...")
    nn_model, nn_pred = _train_nn(X_tr_s, y_tr, X_te_s, y_te)
    results["PyTorch NN"] = {
        "r2": round(r2_score(y_te, nn_pred), 4),
        "mae": round(mean_absolute_error(y_te, nn_pred), 4),
        "pred": nn_pred,
    }
    print(f"  {'PyTorch NN':　<6}  R²={results['PyTorch NN']['r2']:.4f}  MAE={results['PyTorch NN']['mae']:.4f}")

    # 特征重要性
    rf = results.get("随机森林", {}).get("_model")
    rf_model = RandomForestRegressor(200, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1)
    rf_model.fit(X_tr, y_tr)
    results["_rf_importance"] = rf_model.feature_importances_
    results["_y_test"] = y_te

    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.save(nn_model.state_dict(), os.path.join(MODELS_DIR, "grade_net.pth"))
    return results
