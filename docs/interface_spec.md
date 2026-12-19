# 公共接口设计

数据模块、[公共训练循环及基础评价](training_smoke.md)已完成小规模验证。注册入口支持 MSE 与均匀权重 FFT Loss。频域评价可选，五种正式模型与正式频段参数待全组评审。上游行为和本组扩展的区别见[源码核验](official_implementation_analysis.md)。训练入口中每个样本是一张图或一段信号，模型边界不带批次维。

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

`build_model(name, config, input_dim, output_dim)` 位于 [models/__init__.py](../models/__init__.py)，只注册 `tiny_mlp` 和 `official_cafe`。后者为上游 CAFE_Net 适配层（CAFE+ 结构），不代表正式基线已验收。正式注册名建议 `mlp`、`rff`、`rff_chebyshev`、`cafe`、`cafe_plus`，待评审。config 为 model.params 模型参数字典，维度由显式参数决定，一维 (1,1)，二维 (2,3)。未知名称、冲突维度和未支持参数应明确报错。初始化在固定随机种子之后，框架负责将模型和数据移到相同设备，默认 float32。

- `prediction = model(coords)` 保留点数、顺序和设备。上游 CAFE_Net 在适配层输入处增加 batch=1，输出处仅 squeeze(0)，保留单点或单通道维。设置 in_features 和 out_features，不直接沿用默认值处理一维。
- 可选 `prediction, features = model.forward_with_features(coords, layers)`。layers 是层名序列，features 为同次前向的字典，值 [N,F]、同设备，默认 detach 供分析。建议键 encoder_rff、encoder_cheb、mult_block、backbone，按实际结构提供，不支持的层报 KeyError。若使用钩子，调用结束或异常时都要解除。该方法不改变基础 forward 的返回类型。

## 损失模块

[losses/__init__.py](../losses/__init__.py) 的 `build_loss(name, params)` 构造 `mse` 或 `fft`。MSE 用空参数和 flat 布局。FFT 的 `loss.params.input_layout` 取 `signal` 或 `image`。Trainer._objective 在训练和评价时统一通过 `loss_inputs` 将两输入按声明的布局转换，保留自动求导。FFT Loss 直接使用转换后的布局。

`loss = criterion(prediction, target)` 返回同设备 float32 标量，训练时保留到预测的梯度。两输入必须同形、同设备、同 dtype，拒绝隐式广播。训练框架负责校验顺序、完整性及采样间隔，按损失所需布局对两者做完全相同的变换，负责清梯度、反传和更新。损失模块只负责目标函数与归约，不自行猜测 H、W 或重排样本。

| 类型 | 传给 criterion 的形状 | 变换与归约约定 |
|---|---|---|
| MSE | [N,1] 或 [H*W,3] | 训练量程下全部标量的平方误差均值 |
| 一维 FFT | [1,C,N]，本阶段 C=1 | 按时间顺序将 [N,C] 转 CN 加批次维，仅变换 dim=-1 |
| 二维 FFT | [1,C,H,W] | restore_image 后加批次维，仅变换 dim=(-2,-1) |

频域设计采用完整复数 FFT、`norm="ortho"`，不对通道或批次变换。只接受完整等间距网格，乱序须先按已知索引无损还原，缺点、重复点、随机子集或非均匀采样均拒绝。允许分块前向后按原序拼全且保留梯度。对照实验的 MSE 使用同一完整网格。

无权频谱差的模平方总和等于空间残差平方总和。分别除以相同的标量总数，损失值与对预测的梯度均应在浮点容差内与 MSE 一致。测试覆盖奇偶长度、非方形和多通道。

固定频率权重可通过 `FFTLoss(input_layout, weight=weight, mix=λ)` 在 Python 中预检。`weight` 的形状是 [N] 或 [H,W]，频点顺序与未移位的完整双边 FFT 一致。权重必须有限、非负，且至少一个频点权重大于零。模块将其归一化至均值 1，并计算 (1−λ)MSE + λLfreq。正式频段、权重、λ 及加权 YAML 接入待评审。详见[损失接入](../losses/README.md)。

## 评价模块

统一入口位于 [metrics/__init__.py](../metrics/__init__.py)。Trainer 绑定任务信息并调用 `evaluate(prediction, target, *, task_type="image", normalize=False, reference_peak=None, sample_rate_hz=None, grid_shape=None, frequency=None)`。图像须按输入量程显式传入 normalize。额外返回 train_mse、exact_match 和 psnr_reason。exact_match 仅供诊断，不写入 metrics.csv。日志 loss 为同一权重下实际优化目标的独立计算值，不能直接用 train_mse 代填。

`metrics = evaluate(prediction, target)` 使用基础扁平形状，返回 Python 字典，不保留计算图。Trainer 在每个评价点复用同一次前向结果。task_type 取自 experiment，sample_rate_hz、grid_shape、normalize 取自 data，reference_peak 和 frequency 取自 evaluation。两类指标分别从原始张量恢复评价量程，避免重复缩放。先检查输入形状、有限性和量程元数据。

- 二维图像：统一转至单位峰值量程。默认训练量程下两者各做 p/2+0.5，已在单位量程时不重复转换。预测不裁剪、不量化。mse 为整图所有 RGB 标量的均方误差，psnr 为 −10 log10(mse) dB。MSE 为零时返回正无穷，不加 epsilon。summary.json 中对应的 `psnr` 为 null，`psnr_reason` 为 `mse_zero`。有参考峰值的一维信号沿用该规则。训练量程的 MSE 单独标记 train_mse，默认等于 4×mse。
- 一维信号：mse 使用还原后的物理幅值。仅在预先给定正的固定参考峰值 A 时计算 psnr=10 log10(A²/mse)，零误差同上。未给定时 psnr 返回 None 并标记原因，不从预测或本次样本峰值推算。
- frequency 缺省或为 None 时不执行 FFT，low_freq_error、mid_freq_error、high_freq_error 保持 None。启用时传入包含 boundaries 和 relative_energy_tol 的字典，返回[全部 18 个频域字段](../metrics/README.md)。一维要求真实采样率，二维要求实际 (H,W)。空频段等未定义值写成 JSON null 和 CSV 空值。

## 数据层验收条件

用[官方一致性脚本](../experiments/A_integration/verify_datasets.py)对照正方形和两个方向的矩形，逐点比较并检查 restore 与 flatten 互逆。[单元测试](../tests/test_datasets.py)另测灰度及 RGBA 转 RGB、单点轴、非连续张量、非法尺寸、物理时间间隔和 CPU/CUDA 一致性。
