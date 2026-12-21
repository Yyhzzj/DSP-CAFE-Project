# 公共接口设计

数据模块、[公共训练循环及基础评价](training_smoke.md)已完成小规模验证。五种基线已接入可选频域评价。已接入均匀与分频段加权 FFT 损失，正式模型预算和频段参数待全组评审。上游行为和本组扩展的区别见[源码核验](official_implementation_analysis.md)。训练入口中每个样本是一张图或一段信号，模型边界不带批次维。

| 任务 | coords | prediction 与 target | 必须随样本保留 |
|---|---|---|---|
| 一维 | [N,1] | [N,1] | time_s、sample_rate_hz、t0_s、N、幅值单位及缩放 |
| 二维 RGB | [H*W,2] | [H*W,3] | grid_shape=(H,W)、原图尺寸、变换与颜色范围 |

## 数据模块

除特别注明，返回 torch.float32 Tensor。创建函数默认 device="cpu"，允许显式传入 torch.device 或设备字符串。展平、恢复只做布局转换，保留 dtype、设备、梯度和数值。N、H、W 为正整数。非法尺寸或不匹配形状抛 ValueError，不从点数推断方形边长。

| 数据函数签名 | 返回值与约束 |
|---|---|
| `load_image(path, *, size=None, normalize=True, device="cpu")` | path 为 str 或 Path。返回 `(image,grid_shape)`，image 为 RGB [3,H,W]。普通 8 位图用 PIL 转 RGB。size=None 保留尺寸，指定 (H,W) 时先对 PIL 图像做双线性 Resize，记录插值及抗锯齿设置。ToTensor 后为 [0,1]，normalize=True 时为 2p−1。复核常规 Demo 时显式提供方形尺寸。MAT 暂不支持 |
| `make_1d_coordinates(n, sample_rate_hz, *, t0_s=0.0, device="cpu")` | 返回 `(coords,time_s)`，均 [N,1]、同设备。coords 为 float32，按样本序号在 [-1,1] 等距含端点。time_s 为 float64，值为 t0_s+i/sample_rate_hz 秒，i=0…N−1。采样率须有限且为正，起点有限 |
| `make_2d_grid(grid_shape, *, device="cpu")` | 输入 (H,W)，返回 [H*W,2]。各轴分别 linspace(-1,1)，meshgrid(y,x,indexing="ij")。先行坐标 y 后列坐标 x。二维及一维单点轴统一取 -1 |
| `flatten_image(image)` | 输入 [C,H,W]，返回 `(pixels,(H,W))`。按 HWC 顺序展平，pixels 为 [H*W,C]，第 rW+c 行等于 image[:,r,c]。C≥1，RGB 时为 3 |
| `restore_image(pixels, grid_shape)` | 输入 [H*W,C] 和 (H,W)，先 reshape 为 HWC，再转 CHW，返回 [C,H,W]。不自动裁剪或反归一化。非连续输入也应支持 |

一维真实时间间隔为 1/fs，DFT 频率间隔为 fs/N，不能将模型坐标步长当作秒。默认保留原信号幅值，无固定数值界限，若缩放须记录可逆变换。二维训练目标默认 [-1,1]。预测为有限实数，不强制限制到目标范围。

### 输入校验与边界行为

- size 与 grid_shape 接受两个正整数构成的元组或列表（便于读取 YAML）。返回的 grid_shape 总是处理后的实际 (H,W) 元组，原文件尺寸另由调用方记录。缩放使用 PIL 双线性插值，按 PIL 规则抗锯齿。灰度复制到 RGB 三通道，RGBA 舍弃 alpha，不做背景合成。
- 采样率单位为 Hz（每秒采样点数），t0_s 单位为秒。n=1 时返回坐标 -1 和起点 t0_s。非法采样率、起点或点数抛 ValueError，数值参数不接受布尔值。
- 空间尺寸、通道数和点数均不得为零。形状不符抛 ValueError，布局转换传入非 Tensor 抛 TypeError。调用方负责保留正确的 H、W，单凭点数不能识别高宽互换。
- 不支持 .mat，抛 ValueError。保留文件系统、Pillow 解码和 PyTorch 设备异常，不自动切换设备。

## 模型模块

`build_model(name, config, input_dim, output_dim)` 位于 [models/__init__.py](../models/__init__.py)。已注册 `mlp`、`rff`、`rff_chebyshev`、`cafe`、`cafe_plus`，保留 `tiny_mlp` 和官方适配器 `official_cafe`。在固定种子后用 `model.params` 构造，维度单独传入，一维为 (1,1)，二维为 (2,3)。模型和数据使用同一设备、float32。

公共工厂和 `training_config.validate_config` 共享 `validate_model_params`，键必须与[字段表](../models/param_fields.py)完全相同。拒绝布尔值、非有限值、维度覆盖、缺键及额外字段。除正有限数 `rff_scale` 外，参数均为整数。映射大小 M、切比雪夫阶数 J、分支数必须大于 0。

| 模型 | hidden_features | hidden_layers |
|---|---|---|
| tiny_mlp | 正整数 | 无此键 |
| mlp | 正整数 | 非负，0 时直接线性读出坐标 |
| rff、cafe | 非负，0 取 2M | 非负，0 保留投影或乘积块和输出头 |
| rff_chebyshev、cafe_plus、official_cafe | 非负，0 取 2M + J×input_dim | 同上 |

- `prediction = model(coords)` 保留点数、顺序和设备。上游 CAFE_Net 在适配层输入处增加 batch=1，输出处仅 squeeze(0)，保留单点或单通道维。设置 in_features 和 out_features，不直接沿用默认值处理一维。
- 五种基线均支持 `names = model.feature_names()` 和 `prediction, features = model.forward_with_features(coords, names, detach=True)`。可指定子集，未知层报 KeyError。特征为同次前向的 [N,F] 同设备字典，默认脱离梯度图。传入 `detach=False` 保留已有梯度连接。两个旧测试模型只要求普通前向。
- 五种基线均提供 backbone。四种编码模型另有 encoder_rff、encoded。含切比雪夫的模型另有 encoder_cheb，采用乘法的模型另有 mult_block。详见[模型说明](../models/README.md)。

### 参数量与冻结矩阵

`summary.json` 和 `environment.json` 的 `total_parameters` 对全部 `model.parameters()` 累加 numel，`trainable_parameters` 仅累加 requires_grad=True 的参数。[预算表](../experiments/B_model_tests/param_table.csv)按后者比较。MLP 使用 4 个隐藏层，其他模型主干使用 1 层，预算接近，深度不同。正式对照须披露该差异。

本地四种编码模型的 `encoder_rff.B` 是持久缓冲区，不进优化器和两种参数计数。官方模型用冻结 Parameter，计入总量，排除在可训练量之外。两者均在 state_dict 中保存 B，官方适配器增加 `network.` 前缀。[验收记录](../experiments/A_integration/model_integration.csv)单列 `frozen_B` 元素数 M×input_dim，MLP 为 0。M=88 时官方一维总量 170863、可训练 170775，二维总量 224615、可训练 224439。

## 损失模块

[losses/__init__.py](../losses/__init__.py) 的 `validate_loss(name, params, *, task_type=None, data=None, evaluation=None)` 和同签名的 `build_loss` 分别由 validate_config 与 train.prepare 调用。公共入口传入 experiment.task_type、data、evaluation，不复制采样率、尺寸或边界。旧的两参数 mse 与指定布局的 fft 调用保留。Trainer._objective 在训练和评价时统一通过 `loss_inputs` 适配预测和目标。MSE 使用 flat。两种 FFT 损失在 criterion 上声明 `input_layout` 为 signal 或 image，由该入口转置或调用支持自动求导的 restore_image，损失内部禁止再次调整布局。该机制仅做布局转换。

`loss = criterion(prediction, target)` 返回同设备 float32 标量，训练时保留到预测的梯度。两输入必须同形、同设备、同 dtype，拒绝隐式广播。训练框架负责校验顺序、完整性及采样间隔，按损失所需布局对两者做完全相同的变换，负责清梯度、反传和更新。损失模块只负责目标函数与归约，不自行猜测 H、W 或重排样本。

| 类型 | 传给 criterion 的形状 | 变换与归约约定 |
|---|---|---|
| MSE | [N,1] 或 [H*W,3] | 训练量程下全部标量的平方误差均值 |
| 一维 FFT | [1,C,N]，本阶段 C=1 | 按时间顺序将 [N,C] 转 CN 加批次维，仅变换 dim=-1 |
| 二维 FFT | [1,C,H,W] | restore_image 后加批次维，仅变换 dim=(-2,-1) |

频域设计采用完整复数 FFT、`norm="ortho"`，不对通道或批次变换。只接受完整等间距网格，乱序须先按已知索引无损还原，缺点、重复点、随机子集或非均匀采样均拒绝。允许分块前向后按原序拼全且保留梯度。对照实验的 MSE 使用同一完整网格。

[损失配置与调用示例](../losses/README.md)沿用八段 YAML。

- `mse` 要求空 params。`fft` 只接受 input_layout，必须等于任务名。完整频谱残差能量对全部标量取均值，与训练量程下的 train_mse 数值和梯度等价。两者均可禁用频域评价。
- `fft_weighted` 的 params 仅含 band_weights（low、mid、high）与 mix。必须启用完整 evaluation.frequency。按任务复用 make_1d_frequency_masks 或 make_2d_frequency_masks，掩码使用真实采样率或实际网格。权重有限非负，实际网格至少有一个正权重频点。构造时将各频点权重除以全网格均值并注册为 buffer。relative_energy_tol 只用于评价。
- 令 R 为训练量程残差，W 为归一化权重，λ = mix ∈ [0,1]。优化目标为 (1−λ) mean(R²) + λ mean(W · |FFT(R)|²)。对所有通道和频点共同取均值。频域评价在 no_grad 下独立进行，选择最佳模型仍按一维最小 mse 或二维最大 psnr。正式频段、权重及 mix 待定。

## 评价模块

统一入口位于 [metrics/__init__.py](../metrics/__init__.py)。Trainer 绑定任务信息并调用 `evaluate(prediction, target, *, task_type="image", normalize=False, reference_peak=None, sample_rate_hz=None, grid_shape=None, frequency=None)`。图像须按输入量程显式传入 normalize。额外返回 train_mse、exact_match 和 psnr_reason。exact_match 仅供诊断，不写入 metrics.csv。日志 loss 为同一权重下实际优化目标的独立计算值，不能直接用 train_mse 代填。

`metrics = evaluate(prediction, target)` 使用基础扁平形状，返回 Python 字典，不保留计算图。Trainer 在每个评价点复用同一次前向结果。task_type 取自 experiment，sample_rate_hz、grid_shape、normalize 取自 data，reference_peak 和 frequency 取自 evaluation。两类指标分别从原始张量恢复评价量程，避免重复缩放。先检查输入形状、有限性和量程元数据。

- 二维图像：统一转至单位峰值量程。默认训练量程下两者各做 p/2+0.5，已在单位量程时不重复转换。预测不裁剪、不量化。mse 为整图所有 RGB 标量的均方误差，psnr 为 −10 log10(mse) dB。MSE 为零时返回正无穷，不加 epsilon。summary.json 中对应的 `psnr` 为 null，`psnr_reason` 为 `mse_zero`。有参考峰值的一维信号沿用该规则。训练量程的 MSE 单独标记 train_mse，默认等于 4×mse。
- 一维信号：mse 使用还原后的物理幅值。仅在预先给定正的固定参考峰值 A 时计算 psnr=10 log10(A²/mse)，零误差同上。未给定时 psnr 返回 None 并标记原因，不从预测或本次样本峰值推算。
- frequency 缺省或为 None 时 evaluate 不执行 FFT，low_freq_error、mid_freq_error、high_freq_error 保持 None。启用时传入包含 boundaries 和 relative_energy_tol 的字典，返回[全部 18 个频域字段](../metrics/README.md)。一维要求真实采样率，二维要求实际 (H,W)。空频段等未定义值写成 JSON null 和 CSV 空值。

## 批量任务接口

[任务清单](../experiments/gpu_jobs.csv)与[数据清单](../data/manifest.csv)由 `data_id` 关联。job_id 标识一次任务分配，一次重试产生新的尝试目录。任务清单中的 git_commit 固定代码，job.json 的 actual_commit 记录启动时 HEAD。配置仍是八段 YAML。脚本先调用 load_config 校验，再以当前解释器启动独立子进程，复用 `train.prepare(cfg)` 和 `Trainer.fit(coords, target)`。仅覆盖运行设备与独立输出根目录。

- 训练前计算全部持久模型状态的 initial_state_sha256。config_key 用于发现重复实验，pair_key 额外排除损失配置。两者均保留实际设备、固定提交和数据校验值。比较范围及基线复用见[协作指南](gpu_workflow.md)。
- 通过 receipt.json 回传实际训练目录名。只有子进程正常退出、汇总确认完成且预期文件存在才记录 completed。任务失败保留诊断，未生成运行目录时 run_id 为空。
- collect_results.py 按实际 run_id 核对配置、环境、日志与汇总，分别输出 best 和 final 指标。失败记录不填性能值。信号无参考峰值、零误差 PSNR 和未定义频段保留空值，PSNR 原因沿用原记录。 每个前缀对应 frequency_mse、frequency_time_mse、parseval_error 以及 low、mid、high 各自的 bin_count、freq_error、mse_contribution、error_share、relative_energy_error。保留原列并追加新增字段。旧版本无记录时留空。

## 数据层验收条件

用[官方一致性脚本](../experiments/A_integration/verify_datasets.py)对照正方形和两个方向的矩形，逐点比较并检查 restore 与 flatten 互逆。[单元测试](../tests/test_datasets.py)另测灰度及 RGBA 转 RGB、单点轴、非连续张量、非法尺寸、物理时间间隔和 CPU/CUDA 一致性。
