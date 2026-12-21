# C_image_fitting

王添悦 负责二维图像拟合与论文复现，使用 `exp/image-fitting` 分支。

## 当前状态

- ✅ 已完成公共框架的 smoke 验证与四项补测：矩形图片、最佳模型重建、评价量程、配对条件。
- ⬜ **尚未开始 formal 论文复现**：正式图片授权、五模型、参数预算、频段边界等依赖未齐（见下文「基线 vs 论文差异」）。
- 本机无 CUDA（`nvidia-smi not found`），所有 smoke 均在 CPU 运行；CUDA 链路记「跳过」。

## 复现条件（smoke 验证）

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
- 预算：num_steps=5、log_interval=2。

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
| 模型 | tiny_mlp、official_cafe（CAFE+） | 五模型（mlp/rff/rff_chebyshev/cafe/cafe_plus）未注册 |
| 预算 | num_steps=5 接口测试 | 正式步数/宽度/参数量预算未确认 |
| 频段 | 边界候选 1/3、2/3 | 正式频段边界未确认 |
| 设备 | CPU only | 正式需 CPU + CUDA 对照 |

**smoke 数值（train_mse/mse/psnr）是接口连通性检查值，不进入正式排名，不视为论文复现结果。**

## 运行

```powershell
python -B train.py --config configs/smoke_tiny.yaml --device cpu
python -B train.py --config configs/smoke_cafe.yaml --device cpu
python -B train.py --config configs/experiments/smoke_rect_5x7.yaml --device cpu
python -B experiments/C_image_fitting/verify_rectangular_and_range.py
python -B experiments/C_image_fitting/verify_best_reconstruction_and_paired.py
```

配置与结果按[实验协议](../../docs/experiment_protocol.md)登记。
