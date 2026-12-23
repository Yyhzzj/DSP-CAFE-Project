# 二维图像拟合 · 正式实验方案（v1 草案）

> 负责人：王添悦。本方案为**待小组确认的草案**，确认后才批量运行。
> 基线框架：`origin/main`（提交 51165fa），官方 CAFE 子模块固定 `e4bfb3309f81f7400a6dc18f8e38d464867c9fba`。

## 1. 论文实验设置（整理）与复现范围

来源：[CAFE CVPR2026 论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Ke_Content-Aware_Frequency_Encoding_for_Implicit_Neural_Representations_with_Fourier-Chebyshev_Features_CVPR_2026_paper.pdf) 与[官方实现核验](docs/official_implementation_analysis.md)。

| 项目 | 论文/官方脚本 | 本组 pilot 现状 |
|---|---|---|
| 任务 | 二维 RGB 图像拟合 | 同 |
| 数据 | FINER 的 8 张 DIV2K 图像 | 仅 `third_party/CAFE/data/04.png` |
| 边长 | 512（脚本默认） | 256 / 512 |
| 模型 | MLP / RFF / RFF+Cheb / CAFE / CAFE+ | 已注册并参数对齐 |
| RFF 尺度 | 30 | 30 |
| 优化器 | Adam | Adam |
| 学习率 | 0.02 | 0.001 |
| 调度 | cosine（T_max=6001, eta_min=1e-5） | cosine（T_max=num_steps, eta_min=0） |
| 迭代 | 6000 | 300 |
| 梯度裁剪 | 1.0 | 1.0 |
| 参数量 | 约 0.22M / 0.33M 两档 | 对齐约 0.224M |
| 评价 | PSNR = −10·log10(train_mse/4)，每 200 步 | 同公式，每 25 步 |

**需复现的内容**：
1. **五模型二维拟合对比**（核心结果，对应论文表/图）：MLP < RFF < RFF+Cheb < CAFE < CAFE+ 的 PSNR 排序。
2. **结构消融**：逐个加入 Fourier 编码、Chebyshev 特征、乘法交互，验证每项增益。
3. **FFT 频域损失对照**（本组扩展）：CAFE+ 在 mse / fft / fft_weighted 下的差异。

## 2. 图片方案（数据清单）

### 推荐方案：直接使用仓库已有三张图（无需你提供）✅ 已确认

`third_party/CAFE/data/` 下已有三张纹理/频率特征不同的 RGB 图：

| 图片 | 原生尺寸 | 来源 | 特征（实测） |
|---|---|---|---|
| `04.png` | 512×512 | CAFE 官方仓库默认测试图 | 纹理最强（mean_grad 0.087），低频占比 99.5% |
| `0891_half.png` | 1020×834（非方） | DIV2K 0891 降采样 | 中等纹理（0.074），自然图像 |
| `pepper.tiff` | 512×512 | 经典 SIPI pepper | 最平滑（0.046） |

三者 mean_grad 差异明显（0.087 / 0.074 / 0.046），满足「不同纹理与频率特征」；且 `0891_half` 天然非方，可额外覆盖非方输入。

### 预处理（统一）

- 读入后 `Resize` 到正方形（边长 256 或 512），插值 **PIL 双线性**（`Image.Resampling.BILINEAR`），非方图强制方形（与官方脚本一致，不保留宽高比）。
- `convert('RGB')`，8 位 → float32 → ÷255 → `2p−1` 归一化到 [-1,1]（`normalize=true`）。
- 坐标 `(y,x)` 行优先，`grid_shape=(H,W)` 随数据传递。

### 是否需要你提供图片？

- **用推荐方案：不需要**，仓库已有三张。
- **若要更贴近论文（DIV2K 8 图）**：需要你提供 DIV2K 图片。条件：3 张自然 RGB 图、原生边长 ≥512、来源与许可可记录、PNG/TIFF 无 alpha（RGBA 会被丢弃 alpha）、纹理特征尽量分散（一张平滑、一张高频细节、一张混合）。

## 3. 训练参数方案（待确认）

| 参数 | 建议值 | 说明 |
|---|---|---|
| 优化器 | adam | 论文同 |
| 学习率 | **0.02**（论文）✅ 已确认 | pilot 用 0.001 已验证收敛，作为回退 |
| 调度 | cosine，T_max=num_steps，eta_min=1e-5 | 论文同（pilot 用 eta_min=0） |
| 迭代步数 | **6000**（论文）✅ 已确认 | 预检/CPU 用 20 步 |
| 梯度裁剪 | 1.0 | 同 |
| weight_decay | 0.0 | 同 |
| 随机种子 | **42 / 43 / 44** | 三种子求均值±标准差 |
| log_interval | 200 | 论文口径（6000 步 → 31 个评价点） |
| 分辨率 | 256（快速）+ 512（主） | 同 pilot |
| 频段边界 | [1/3, 2/3]（归一化径向） | 待全组确认正式边界 |

## 4. 五模型参数量匹配方案（供你告知他人）

锚点为上游 `CAFE_Net`（=CAFE+，M=88, J=30, 3 分支, hidden=236, 深度 1）= **224,439** 可训练参数。四模型对齐到该锚点（ratio 0.997–1.001）：

| 模型 | hidden_layers | hidden_features | rff_mapping_size | rff_scale | cheb_order | num_branches | 可训练参数 | ratio |
|---|---|---|---|---|---|---|---|---|
| mlp | 4 | 272 | - | - | - | - | 224,403 | 1.000 |
| rff | 1 | 392 | 88 | 30 | - | - | 224,619 | 1.001 |
| rff_chebyshev | 1 | 368 | 88 | 30 | 30 | - | 224,115 | 0.999 |
| cafe | 1 | 276 | 88 | 30 | - | 3 | 223,839 | 0.997 |
| cafe_plus（锚点） | 1 | 236 | 88 | 30 | 30 | 3 | 224,439 | 1.000 |

（来源：`experiments/B_model_tests/param_table.csv`；上游冻结 RFF 矩阵 `M·D` 个在上游是 Parameter、本组是 buffer，比较参数量时已扣减。）

## 5. 实验矩阵（批量运行范围）

```
5 模型 × 3 图片 × 2 分辨率 × 3 种子 × 损失
损失：mse（5 模型全跑）；fft / fft_weighted（仅 CAFE+ 对照）
```

- **五模型对比**：5 × 3 图片 × 2 分辨率 × 3 种子 × mse = 90 组。
- **FFT 损失对照**：CAFE+ × 3 图片 × 2 分辨率 × 3 种子 × {mse, fft, fft_weighted} = 18 组。
- 建议先跑 **256 + 单图 04.png + 单种子 42** 的 5 模型 mse（5 组）做快速验证，再扩到全矩阵。

## 6. Pilot 结果回顾（14 组，300 步）

| 模型 | 256 PSNR | 512 PSNR |
|---|---|---|
| mlp | 17.81 | 16.53 |
| rff | 19.66 | 17.70 |
| rff_chebyshev | 28.68 | 24.21 |
| cafe | 33.58 | 26.19 |
| cafe_plus (mse) | 35.46 | 28.80 |
| cafe_plus (fft) | 35.46 | 28.80 |
| cafe_plus (fft_weighted) | 35.68 | 28.84 |

要点：
- 五模型排序与论文一致（MLP < RFF < RFF+Cheb < CAFE < CAFE+）。
- **无权 FFT 与 MSE 数值相等**（正交 FFT，Parseval），只有 `fft_weighted`（band_weights high=2, mix=0.5）略优（+0.2 dB @256）。
- 512 比 256 整体下降（同 300 步拟合 4×点数更难），正式需更多步。

## 7. 待确认（阻塞项）

**已确认（2026-12-23）**：
1. 正式图片 = 仓库三张（04 / 0891_half / pepper）。
2. 学习率 0.02、步数 6000。

**仍待确认**：
3. **正式频段边界**（当前候选 1/3、2/3 把自然图像 ~99.5% 能量划进低频段，需确认是否合理）。
4. **`kind=formal` 尚未实现**：`training_config.py` 目前只接受 `smoke`/`pilot`，pilot 步数上限 500、且锁定 `04.png`。批量正式运行前需为二维增加 `formal` 类型与正式数据登记（参照 `formal_1d_v1` 的做法）。

## 交付物清单

- 实验方案（本文档）
- 数据清单（见 §2）
- 五模型 YAML 配置（`configs/formal_2d_v1/`）
- CPU 小规模预检结果（`precheck_five_models.py` 输出）
- 后续：实验结果表、绘图代码、图表、实验分析（批量运行后）
