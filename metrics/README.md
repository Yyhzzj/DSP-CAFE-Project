# 评价接入

公共 [evaluate](__init__.py) 先计算基础指标，再按 [evaluation.frequency](../configs/README.md) 调用[频域模块](frequency_metrics.py)。省略或设为 null 时跳过评价 FFT（均匀 fft 损失仍独立计算频谱），保留三个空的 *_freq_error 字段。训练目标 loss 由 Trainer 调用实际 criterion 单独记录。

## 频域评价模块

负责人：何宣仪（24334042）

### 功能

- 支持一维信号与二维 RGB 图像的分频段误差评价。
- 使用完整双边 FFT 和 norm="ortho" 正交归一化。
- 提供频率网格与频段掩码生成函数，可供 FFT Loss 复用。
- 计算频段平均误差、MSE 贡献、误差能量占比及相对能量误差。

### 主要接口

- make_1d_frequency_masks
- make_2d_frequency_masks
- compute_frequency_metrics

### 当前进度

公共 Trainer 已接入。可直接调用以下示例，prediction 和 target 为同设备的 float32 张量。

```python
from metrics import evaluate

values = evaluate(prediction, target, task_type="signal", sample_rate_hz=128,
                  frequency={"boundaries": [10.0, 25.0], "relative_energy_tol": 1e-12})
```

一维 [N,1] 保持物理幅值，用真实采样率构造 |f|，只沿时间轴变换。二维 [H×W,3] 使用 grid_shape 恢复行优先 RGB，normalize=True 时将双方映射至单位量程，不裁剪。仅沿 H、W 轴变换，半径为 hypot(fy,fx)/√0.5，两轴单位为 cycles/pixel。未移位的完整双边频谱按低 [0,b1)、中 [b1,b2)、高 [b2,+∞) 分段，DC 属于低频。掩码在 CPU 以 float64 构造，以 b×(1−8×float64 机器精度) 判定边界附近的舍入值，再传至目标设备。

## 18 个频域字段

设 C 为通道数，K 为全部频点数，E 和 T 为归一化正交 FFT 下的残差与目标总能量，下标 b 表示频段。全局 frequency_mse = E/(C×K)，frequency_time_mse 是时域或空间域评价残差的均方，parseval_error 为两者的绝对差。其余字段使用 low、mid、high 前缀。

| 后缀 | 定义 |
|---|---|
| bin_count | K_b，频点数不含通道倍数 |
| freq_error | E_b/(C×K_b)，空段未定义 |
| mse_contribution | E_b/(C×K)，空段为 0，三段之和为 frequency_mse |
| error_share | E_b/E，零残差时未定义 |
| relative_energy_error | E_b/T_b，当 T_b ≤ relative_energy_tol×T 时未定义。包括相位误差，数值可以大于 1 |

频域归约使用 float64，基础 mse 使用 float32，比较时允许浮点误差。未定义值返回 None。

正式频段边界仍待全组确认。
