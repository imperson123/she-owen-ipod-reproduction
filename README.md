# 项目概述

将离群点检测表述为带稀疏均值漂移参数 \(\gamma\) 的惩罚回归，用阈值迭代（Θ-IPOD）同时估计 \(\beta\) 与离群点。

## 环境

```powershell
cd she_owen_ipod_reproduction
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 运行

```powershell
# 低维线性回归 + 垂直离群（主复现）
python run_synthetic.py

# 延展 1：高维稀疏回归 (p=200, n=80) + Lasso-IPOD
python run_highdim.py

# 延展 2：标签污染分类 (15% 翻转) + IPOD-Logistic
python run_classification.py
```

### 主复现输出

- `results.csv` — 各方法 precision / recall / F1、系数误差
- `plots/residual_compare.png` — OLS vs Hard-IPOD 残差
- `plots/outlier_detection.png` — Hard-IPOD 估计的 \(\hat{\gamma}\)
- `plots/coef_error.png` — 回归系数 \(\ell_2\) 误差对比

### 延展输出

| 脚本 | 结果表 | 图 |
|------|--------|-----|
| `run_highdim.py` | `results_highdim.csv` | `highdim_compare.png`, `highdim_gamma.png`, `highdim_coef.png` |
| `run_classification.py` | `results_classification.csv` | `classification_compare.png`, `classification_gamma.png`, `classification_residual.png` |

## 方法

| 方法 | 说明 |
|------|------|
| OLS residual | 普通最小二乘，残差超过 \(2.5\hat\sigma\) 判为离群 |
| Huber residual | Huber 回归，同样残差阈值 |
| Soft-IPOD | 软阈值更新 \(\gamma\) |
| Hard-IPOD | 硬阈值更新 \(\gamma\) |

核心迭代（`ipod.py`）：

| 类 | 模型 | \(\beta\) 更新 | \(\gamma\) 更新 |
|----|------|----------------|----------------|
| `IPOD` | 低维线性 | OLS on \(y-\gamma\) | threshold(\(y-X\beta\)) |
| `IPODLasso` | 高维线性 | Lasso on \(y-\gamma\) | 同上 |
| `IPODLogistic` | 二分类 | IRLS on \(\mathrm{logit}^{-1}(X\beta+b+\gamma)\) | threshold(\(y-\hat p\)) |


源文件：`briefing/briefing.tex`（需 XeLaTeX + ctex）。
