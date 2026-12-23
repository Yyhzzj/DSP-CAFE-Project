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
1. **五模型二维拟合对比**（核心结果，对应论文表/图）：论文报告的 PSNR 排序 MLP < RFF < RFF+Cheb < CAFE < CAFE+ 作为**待验证的假设**——本组实验的目标是检验该排序是否在参数对齐、仓库三图、正式训练设置下成立，而**不是**必须复现出相同数值或顺序。
2. **结构消融**：逐个加入 Fourier 编码、Chebyshev 特征、乘法交互，验证每项增益。
3. **FFT 频域损失对照**（本组扩展，论文未涉及）：CAFE+ 在 mse / fft / fft_weighted 下的差异。

## 2. 图片方案（数据清单）

### 推荐方案：直接使用仓库已有三张图（无需你提供）✅ 已确认

`third_party/CAFE/data/` 下已有三张纹理/频率特征不同的 RGB 图：

| 图片 | 原生尺寸 | 来源 | 特征（实测） |
|---|---|---|---|
| `04.png` | 512×512 | CAFE 官方仓库默认测试图 | 纹理最强（mean_grad 0.087），低频占比 99.5% |
| `0891_half.png` | 1020×834 | DIV2K 0891 降采样 | 中等纹理（0.074），自然图像 |
| `pepper.tiff` | 512×512 | 经典 SIPI pepper | 最平滑（0.046） |

三者 mean_grad 差异明显（0.087 / 0.074 / 0.046），满足「不同纹理与频率特征」。正式实验统一把图片缩放为正方形（见下「预处理」），因此 `0891_half` 的原生非方比例不构成单独的非方输入实验。

**来源与许可**：三张图均取自公开的 `JunboKe0619/CAFE` 子模块（提交 `e4bfb3309f`）`data/` 目录，仅用于本组论文复现与研究，不对外再分发。
- `04.png`：CAFE 官方实现仓库自带测试图。该仓库无 LICENSE 文件（仅有 README.MD 声明为 CVPR2026 官方实现），按「官方实现附件、仅研究复现」对待。
- `0891_half.png`：源自 DIV2K 数据集（E. Agustsson & R. Timofte, "NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study", CVPR Workshops 2017）。DIV2K 仅限研究用途。
- `pepper.tiff`：源自 USC-SIPI 图像数据库（University of Southern California — Signal and Image Processing Institute, sipi.usc.edu/database）"miscellaneous" 卷的经典测试图，研究用途。

**性质说明**：本次是**缩小规模的论文复现 + 扩展实验**——用仓库 3 张图（非论文的 8 张 DIV2K）、参数量对齐单档 0.224M（非论文 0.22M/0.33M 两档），并额外加入 FFT 频域损失对照（论文未涉及，属本组扩展）。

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
| 学习率 | **0.001**（主实验统一设置） | 根据补充稳定性预实验选择；0.02 保留为论文设置敏感性对照 |
| 调度 | cosine，T_max=num_steps，eta_min=1e-5 | 论文同（pilot 用 eta_min=0） |
| 迭代步数 | **6000**（论文）✅ 已确认 | 预检/CPU 用 20 步 |
| 梯度裁剪 | 1.0 | 同 |
| weight_decay | 0.0 | 同 |
| 随机种子 | **42 / 43 / 44** | 三种子求均值±标准差 |
| log_interval | 200 | 论文口径（6000 步 → 31 个评价点） |
| 分辨率 | 256（快速）+ 512（主） | 同 pilot |
| 频段边界 | [1/3, 2/3]（归一化径向） | 见 §8 的频段能量分析与建议 |

补充说明：现有 YAML 和生成器仍为历史候选草案（0.02），由公共框架负责人在 FFT 参数冻结后统一重新生成并校验；不得直接用于正式训练。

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

- **五模型 MSE**：5 模型 × 3 图片 × 2 分辨率 × 3 种子 × mse = **90 组**。
- **CAFE+ 三 Loss 对照**：CAFE+ × 3 图片 × 2 分辨率 × 3 种子 × {mse, fft, fft_weighted} = **54 组**，其中 **18 组 MSE 复用**（已含在五模型 MSE 的 90 组里）。
- **实际总数 = 90 + 54 − 18 = 126 组**（与 `generate_formal_matrix.py` 生成的 126 个配置一致）。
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
- 五模型排序与论文一致（MLP < RFF < RFF+Cheb < CAFE < CAFE+）——但仅作为「假设得到初步支持」，正式实验仍需检验。
- **无权 FFT 与 MSE 数值相等**（正交 FFT，Parseval），只有 `fft_weighted`（band_weights high=2, mix=0.5）略优（+0.2 dB @256）。
- 512 比 256 整体下降（同 300 步拟合 4×点数更难），正式需更多步。

> **CPU 预检验证范围**：`precheck_five_models.py` 沿用 pilot 配置的 lr=**0.001**（与现选主实验学习率一致），其验证范围仅限「五模型能在 CPU 上构造、前反向、训练，且参数量对齐」，**不验证正式长程收敛性或 lr=0.02 下的稳定性**。

## 7. 频段能量分布与正式频段划分建议

用公共接口 `metrics/frequency_metrics.make_2d_frequency_masks`（归一化径向频率 `radius = sqrt(fx²+fy²)/sqrt(0.5)`，未移位 FFT 顺序，边界 [1/3, 2/3]）重算三张图的频段能量与频点数量，脚本与原始数值见 `analyze_image_band_energy.py`：

| 图片 | 分辨率 | 低频 bins | 低频能量 | 中频 bins | 中频能量 | 高频 bins | 高频能量 |
|---|---|---|---|---|---|---|---|
| 04.png | 256 | 11441 | 99.456% | 34308 | 0.511% | 19787 | 0.032% |
| 04.png | 512 | 45749 | 99.298% | 137304 | 0.639% | 79091 | 0.063% |
| 0891_half | 256 | 11441 | 99.079% | 34308 | 0.863% | 19787 | 0.058% |
| 0891_half | 512 | 45749 | 99.394% | 137304 | 0.572% | 79091 | 0.034% |
| pepper | 256 | 11441 | 99.787% | 34308 | 0.200% | 19787 | 0.013% |
| pepper | 512 | 45749 | 99.626% | 137304 | 0.294% | 79091 | 0.081% |

频点数量占比（与分辨率无关）：低频约 17.5%、中频约 52.4%、高频约 30.2%。

**结论与建议**：
- **高频段并不为空**：高频有约 30% 的频点（256 下 19787 个、512 下 79091 个），`high_bin_count > 0`，`high_freq_error` 可正常计算。
- 但**目标高频能量很小**（0.01–0.08%）。这是「目标能量小」，**不是**「频段为空」——空段会使 `freq_error` 未定义，而能量小只是让 `relative_energy_error`（残差/目标能量）在高频段数值不稳定。
- **不能由目标高频能量小推断 FFT 高频权重无效**：`fft_weighted` 的 high 权重作用于该频段的**残差能量**（|F(pred)−F(target)|²），而非目标能量；若模型在高频段有较大预测误差，high 权重仍有作用。
- **建议：正式频段维持 [1/3, 2/3]**（与 pilot、1D 及指标约定一致）。分析以低频为主频段；高频段的 `relative_energy_error` 不可靠，但 `freq_error`、`mse_contribution` 仍有效。

**与郭旭娇同步**：频段边界同时作用于「频域评价」和她的 `fft_weighted`（band_weights low/mid/high）。需告知她：① 二维正式边界暂定 [1/3, 2/3]；② 高频段有 30% 频点但目标能量仅约 0.05%，high 权重作用于残差而非目标，是否保留/调整待统一决定；③ 权重与 mix 保留为候选参数（见 §8）。

## 8. 待确认（阻塞项）

**已确认（2026-12-23）**：
1. 正式图片 = 仓库三张（04 / 0891_half / pepper）。
2. 学习率 0.001、步数 6000（负责人确认；0.02 仅作补充敏感性对照）。

**仍待确认**：
3. **正式频段边界**：见 §7 的频段能量分布与建议（暂定 [1/3, 2/3]，高频段有约 30% 频点但目标能量仅 ~0.05%，需与郭旭娇同步确认）。
4. **`kind=formal` 尚未实现**：`training_config.py` 目前只接受 `smoke`/`pilot`，pilot 步数上限 500、且锁定 `04.png`。批量正式运行前需为二维增加 `formal` 类型与正式数据登记（参照 `formal_1d_v1` 的做法）。
5. **公共部分本次不修改**：正式训练框架、学习率调度器、GPU 任务清单等公共部分不动；FFT Loss 的 band_weights（low/mid/high=1/1/2）与 mix=0.5 暂时保留为候选参数，待之后统一调整。

## 交付物清单

- 实验方案（本文档）
- 数据清单（见 §2）
- 五模型 YAML 配置 + 全矩阵生成（`configs/formal_2d_v1/`，`generate_formal_matrix.py` 生成 126 个）
- CPU 小规模预检结果（`precheck_five_models.py` 输出）
- 后续：实验结果表、绘图代码、图表、实验分析（批量运行后）
