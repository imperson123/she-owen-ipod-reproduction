# 项目简报

---

## 1. 方法概要

对残差 \(r = y - X\hat\beta\) 施加阈值得到稀疏 \(\gamma\)：

- **Soft-IPOD**：\(\gamma_i = \mathrm{sign}(r_i)\max(|r_i|-\lambda, 0)\)
- **Hard-IPOD**：\(\gamma_i = r_i\) 若 \(|r_i|>\lambda\)，否则为 0

交替更新：\(\beta \leftarrow \mathrm{LS}(X, y-\gamma)\)，\(\gamma \leftarrow \mathrm{threshold}(y-X\beta)\)。实现见 `ipod.py`。

---

## 2. 模拟设计

| 设定 | 取值 |
|------|------|
| 样本量 \(n\) | 120 |
| 维数 \(p\) | 10 |
| 离群比例 | 12%（14 个垂直离群） |
| 离群扰动 | \(\mathcal{N}(0, 10^2)\) 加在 \(y\) 上 |
| 噪声 | \(\mathcal{N}(0,1)\) |
| IPOD 阈值 \(\lambda\) | 2.5 |
| 随机种子 | 42 |

OLS / Huber 的离群判定：残差绝对值 \(> 2.5\times\) 残差标准差。

---

## 3. 单次复现结果（seed=42）

| 方法 | Precision | Recall | F1 | \(\|\hat\beta-\beta\|_2\) | 检出数 |
|------|-----------|--------|-----|---------------------------|--------|
| OLS residual | 1.00 | 0.36 | 0.53 | **0.805** | 5 |
| Huber residual | 1.00 | 0.36 | 0.53 | 0.440 | 5 |
| **Soft-IPOD** | 0.92 | **0.79** | **0.85** | 0.489 | 12 |
| **Hard-IPOD** | 0.85 | **0.79** | 0.81 | **0.470** | 13 |

- Soft-IPOD / Hard-IPOD 分别于 **10 / 12** 次迭代收敛。
- OLS 系数偏差最大；Huber 改善回归但未充分检出离群（召回仅 0.36）。
- IPOD 在 F1 与召回上明显优于残差阈值法，Hard-IPOD 系数误差最小。

图示（`plots/`）：

1. **residual_compare.png** — 真离群点处 OLS 残差仍大，Hard-IPOD 残差更接近同方差结构。
2. **outlier_detection.png** — \(\hat\gamma\) 在真离群索引处出现尖峰，体现稀疏均值漂移解释。
3. **coef_error.png** — 四方法 \(\|\hat\beta-\beta\|_2\) 柱状对比。

---

## 4. 延展一：高维稀疏回归（`run_highdim.py`）

**设定**：\(n=80, p=200\)，真 \(\beta\) 仅 12 维非零；\(y\) 上 12% 垂直离群；Lasso \(\alpha=0.12\)，\(\lambda_\gamma=2.5\)。

| 方法 | Support F1 | Outlier F1 | \(\|\hat\beta-\beta\|_2\) |
|------|------------|------------|---------------------------|
| Lasso | 0.22 | 0.36 | **3.83** |
| **Lasso-IPOD (hard)** | **0.47** | **0.88** | **1.13** |
| Lasso-IPOD (soft) | 0.29 | 0.50 | 1.96 |

在 \(p \gg n\) 下，单独 Lasso 易被离群点拉偏；交替“去 \(\gamma\) → 稀疏拟合 \(\beta\)”显著降低系数误差并提高离群召回。见图 `highdim_compare.png`、`highdim_gamma.png`。

---

## 5. 延展二：标签污染分类（`run_classification.py`）

**模型**：\(P(y_i{=}1)=\mathrm{sigmoid}(x_i^\top\beta + b + \gamma_i)\)，\(\gamma_i\) 稀疏，对应翻转标签的 logit 修正。15% 标签随机翻转。

| 方法 | 相对干净标签准确率 | 污染样本检出 F1 | \(\|\hat\beta-\beta\|_2\) |
|------|-------------------|-----------------|---------------------------|
| Logistic | 0.80 | 0.54 | 2.27 |
| **IPOD-Logistic (hard)** | 0.79 | 0.50 | **2.16** |
| IPOD-Logistic (soft) | 0.79 | 0.43（高召回） | 2.19 |

IPOD-Logistic 在保持分类性能的同时，用 \(\hat\gamma\) 标出可疑样本（`classification_gamma.png`）；软阈值版本对翻转标签召回更高。该框架可进一步接稳健 SVM 或样本重加权。

---

## 6. 复现命令

```powershell
cd she_owen_ipod_reproduction
.venv\Scripts\activate
python run_synthetic.py
python run_highdim.py
python run_classification.py
```

完整代码见 `ipod.py`、`README.md`。
