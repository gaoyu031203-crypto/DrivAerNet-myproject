# DrivAerNet MyProject

## 运行方式

1. 安装依赖：

```powershell
pip install -r requirements.txt
```

2. 确保数据文件存在于：

```text
E:\DrivAerNet\myproject\data\DrivAerNet_ParametricData.csv
```

3. 进入 `src` 目录并运行：

```powershell
Set-Location E:\DrivAerNet\myproject\src
python main.py
```

或者直接运行：

```powershell
python E:\DrivAerNet\myproject\src\main.py
```

## 输出

程序会在 `outputs/` 下生成：

- `figures/`
- `metrics/`
- `predictions/`

## 说明

- 默认不启用 AutoGluon：`USE_AUTOGLUON = False`
- 如果要使用 AutoGluon，请先安装 `autogluon.tabular` 并在 `src/config.py` 中将 `USE_AUTOGLUON` 改为 `True`

