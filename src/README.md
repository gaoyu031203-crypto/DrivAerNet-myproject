# DrivAerNet 回归实验说明

本项目用于预测 `Average Cd`，对两个数据集视角进行建模与对比：
- `Fastback_F`：仅使用 `Design_Category == "F"` 的样本
- `Combined_All`：使用全部样本

并输出模型指标、预测结果与可视化图表。

## 1. 项目结构

- `main.py`：完整训练入口（训练 + 评估 + 输出图表）
- `plot_from_metrics.py`：仅基于已有 `model_results.json` 重绘图表（不重复训练）
- `config.py`：路径、模型、训练比例等配置
- `data_loader.py`：数据读取与数据集切分逻辑
- `train.py`：模型构建与训练预测
- `evaluate.py`：指标计算与保存
- `plot_utils.py`：学习曲线、散点图、热力图、95%柱状图

## 2. 环境准备

建议 Python 3.9+。

如果你还没有安装依赖，建议先安装基础依赖：

```powershell
python -m pip install -U pip
python -m pip install -r .\requirements.txt
```

> 说明：
> - `xgboost` / `lightgbm` 未安装时，程序会自动跳过对应模型并打印告警。
> - 如果只想先跑通流程，可先安装基础依赖，不装这两个库。

按需安装可选依赖（想跑对应模型时再装）：

```powershell
python -m pip install xgboost lightgbm
# 可选：AutoML（依赖较重）
# python -m pip install autogluon.tabular
```

## 3. 如何运行

### 3.1 完整训练并输出结果（耗时较长）

```powershell
Set-Location "E:\DrivAerNet\myproject\src"
python .\main.py
```

会生成：
- `outputs/metrics/model_results.json`
- `outputs/predictions/*.csv`
- `outputs/figures/*.png`

### 3.2 仅重绘图表（推荐日常使用，速度快）

前提：`outputs/metrics/model_results.json` 已存在。

```powershell
Set-Location "E:\DrivAerNet\myproject\src"
python .\plot_from_metrics.py
```

会生成/更新：
- `outputs/figures/results_plot.png`（学习曲线）
- `outputs/figures/results_heatmap.png`（各模型/训练比例热力图）
- `outputs/figures/results_95pct_bar.png`（95%训练比例柱状图+CI）

## 4. 图表怎么读

- `results_plot.png`
  - 横轴：训练数据比例（20/40/60/80/95%）
  - 纵轴：`mean_r2`
  - 阴影：置信区间 `ci`
  - 用途：看模型随数据量增加的提升趋势

- `results_heatmap.png`
  - 行：模型，列：训练比例，颜色/数字：`mean_r2`
  - 用途：快速找每个数据集下最优模型与最佳训练比例

- `results_95pct_bar.png`
  - 展示 95% 训练比例下各模型 `mean_r2`，误差线为 `ci`
  - 用途：用于最终模型选择与汇报

## 5. 常见问题

### 5.1 报错：`No module named 'xgboost'`

安装即可：

```powershell
python -m pip install xgboost
```

若暂时不装，程序会跳过 XGBoost（不影响其他模型运行）。

### 5.2 我只想跑一个数据集（例如 `Fastback_F`）

在 `config.py` 中修改：

```python
DATASET_NAMES = ["Fastback_F"]
```

## 第一阶段完成情况与结论摘要

### 第一阶段目标

- 输入：车体参数表（结构化特征）
- 输出：`Average Cd`
- 任务：回归预测（baseline）
- 目的：先打通“数据读取 -> 训练 -> 评估 -> 画图 -> 保存结果”的完整主线流程

### 第一阶段已完成的具体内容

- 数据处理：已完成原始数据读取、`Design_Category` 构造、特征与标签拆分、训练测试集划分
- 数据集视角：已完成 `Fastback_F` 与 `Combined_All` 两种建模口径
- 模型训练：已完成 `RandomForest`、`GradientBoosting`、`XGBoost`、`LightGBM` 多模型对比
- 学习曲线实验：已完成 20/40/60/80/95% 训练比例、每个比例 `N_SPLITS=20` 次重复评估
- 指标统计：已输出 `r2`、`mae`、`rmse`，并汇总 `mean_r2`、`std_r2`、`ci`
- 结果产出：已生成指标 JSON、预测 CSV、散点图、学习曲线图、热力图、95%柱状图

### 第一阶段结论摘要

- `Fastback_F`：在 95% 训练比例下，`GradientBoosting` 表现最佳，`mean_r2 = 0.7641`，可作为该视角当前 baseline 首选
- `Combined_All`：在 95% 训练比例下，`LightGBM` 表现最佳，`mean_r2 = 0.7859`，可作为全量数据视角当前 baseline 首选
- 整体趋势：随训练数据比例从 20% 增加到 95%，各模型 `mean_r2` 均有提升，说明当前特征表对 `Average Cd` 具有可学习性

### 下一步建议

- 在首选模型基础上做参数搜索与特征重要性分析，提升精度并增强可解释性
- 固化一次“可复现实验配置”（依赖版本、随机种子、配置快照）用于后续迭代对比
- 将该 baseline 作为后续几何/深度模型的对照基线，持续比较增益

## 6. Git 最小工作流（推荐）

每次改完代码，建议执行：

```powershell
git status
git add src\main.py src\plot_utils.py src\plot_from_metrics.py src\README.md
git commit -m "feat: add model result visualizations"
git log --oneline -n 10
```

常用排查：

```powershell
git diff
git show <commit_id>
git blame src\main.py
```

## 7. 建议的提交信息格式

- `feat:` 新功能
- `fix:` 修复问题
- `docs:` 文档更新
- `refactor:` 重构（不改变行为）
- `exp:` 实验性改动

示例：
- `feat: add r2 heatmap and 95pct bar chart`
- `docs: add project README and git workflow`
