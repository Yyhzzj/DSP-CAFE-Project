# C_image_fitting

王添悦 负责二维图像拟合与论文复现，使用 `exp/image-fitting` 分支。

## 当前状态

- ✅ 已完成公共框架的 smoke 验证与四项补测：矩形图片、最佳模型重建、评价量程、配对条件。
- 正式论文复现尚未开始。五模型已注册，正式图片授权与 ID、模型预算、训练设置和频段边界仍需确认。
- 王添悦提交 PR #5 时在 CPU 上验证，当时未检测到 CUDA，GPU 项跳过。下节另列集成环境的复测结果。

## PR #5 合并后的集成复测

在 `ccfbf6e` 基线上使用 cafe_dsp、PyTorch 2.6.0+cu124 和 RTX 4060 Laptop GPU。以下检查独立于 unittest，原脚本保留不变。

| 检查 | 设备 | 结果 |
|---|---|---|
| verify_rectangular_and_range.py | auto 选 CUDA，另在 CPU 子进程重跑 | 各 18 项通过。临时 5×7 RGB 文件、重建尺寸、每个日志步的 MSE/PSNR 和零误差 JSON 均通过 |
| verify_best_reconstruction_and_paired.py | 脚本指定 CPU | 20 项通过。最佳步 0 优于末步 1，重建与残差图逐像素匹配最佳权重，初始条件、独立优化器及官方冻结 B 通过 |
| smoke_rect_5x7.yaml | CPU、CUDA | 各运行 5 步。末步 MSE 0.09598018，PSNR 10.17818 dB，两张 RGB 图片均为宽 7 高 5，best 与 last 的指标对应汇总 |

两种 5×7 输入要区分。配置文件生成合成目标，矩形脚本从 `smoke_tiny.yaml` 派生配置，读取带位置编码的临时 PNG。脚本跟随 auto，在有 GPU 的机器上可仅为该子进程设置 `CUDA_VISIBLE_DEVICES=-1` 复测 CPU。五模型的 8×12 图像验证见[独立记录](../A_integration/model_integration.csv)。

## PR #5 原始复现条件（CPU smoke）

### 官方代码与环境

- 官方 CAFE 子模块固定提交：`e4bfb3309f81f7400a6dc18f8e38d464867c9fba`（见[版本记录](../../docs/official_code_version.md)）。
- 环境 `cafe_dsp`：Python 3.11.18、torch 2.6.0+cu124、torchvision 0.21.0+cu124、numpy 2.4.6、scipy 1.17.1、Pillow 13.0.0、PyYAML 6.0.5、pytest 9.2.0。

### 数据

- dtype 一律 torch.float32，设备 CPU。
- 归一化 `normalize=true`：8 位 RGB 先 ÷255 到 [0,1]，再 2p−1 到 [-1,1]（训练量程）；评价时映射回单位量程 [0,1]。
- smoke 默认合成 RGB 目标 `(y, x, x·y)`：`data_id=synthetic_rgb`、`grid_shape=[8,12]`（源尺寸即网格尺寸，无缩放）。
- 矩形补测用 5×7 非方形网格（`data_id=rect_5x7_synthetic`，`data_path=null`），验证坐标 (y,x) 与像素按行优先一一对应、无高宽互换。真实图片经 `load_image` 读取时，缩放插值为 PIL 双线性（`Image.Resampling.BILINEAR`），源尺寸与目标网格一致时不产生实际缩放。

### 模型与训练

- 模型：`tiny_mlp`（hidden_features=16）、`official_cafe`（CAFE+ 结构，hidden_features=236、rff_mapping_size=88、rff_scale=30、cheb_order=30、num_branches=3；RFF 矩阵冻结）。
- 种子：`seed=42`（在数据与模型构造前固定 Python/NumPy/torch 种子）。
- 优化器/调度：默认 adam + cosine（T_max=num_steps）；补测用 sgd(lr=6.0) 制造「最佳步 ≠ 末步」。
- 常规配置运行 5 步，每 2 步及末步评价。最佳步反例和官方冻结矩阵检查各运行 1 步。

### 评价

- 指标 mse、psnr（图像 `mse=train_mse/4`、`psnr=-10·log10(mse)`）；可选频域评价（18 个字段）。
- 最佳选择：最高 PSNR，同分取最早步。

## 验证脚本

- `verify_rectangular_and_range.py`：矩形图片端到端 + 量程换算 + 零 MSE 处理。
- `verify_best_reconstruction_and_paired.py`：最佳模型重建逐像素一致性 + 配对条件 + 冻结 RFF。

## 基线 vs 论文差异

| 项 | 当前状态 | 论文目标 / 待确认 |
|---|---|---|
| 数据 | smoke 合成图 + 5×7 矩形 | 正式图片授权与 data_id 未确认 |
| 模型 | 原脚本使用 tiny_mlp、official_cafe，公共工厂已注册[五种基线](../../docs/interface_spec.md#模型模块) | 正式对照的结构与预算待定 |
| 预算 | num_steps=5 接口测试 | 正式步数/宽度/参数量预算未确认 |
| 频段 | 边界候选 1/3、2/3 | 正式频段边界未确认 |
| 设备 | 原始验证仅 CPU，集成复测按上表区分设备 | 正式设备和计时条件待定 |

**smoke 数值（train_mse/mse/psnr）是接口连通性检查值，不进入正式排名，不视为论文复现结果。**

## 运行

```powershell
python -B train.py --config configs/smoke_tiny.yaml --device cpu
python -B train.py --config configs/smoke_cafe.yaml --device cpu
python -B train.py --config configs/experiments/smoke_rect_5x7.yaml --device cpu
python -B train.py --config configs/experiments/smoke_rect_5x7.yaml --device cuda
python -B experiments/C_image_fitting/verify_rectangular_and_range.py
python -B experiments/C_image_fitting/verify_best_reconstruction_and_paired.py
```

配置与结果按[实验协议](../../docs/experiment_protocol.md)登记。
