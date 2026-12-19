# 损失接入

## 均匀权重 FFT Loss

现成的 [二维 CAFE+ smoke](../configs/experiments/fft_loss.yaml) 可通过 `python -B train.py --config configs/experiments/fft_loss.yaml --device cpu` 运行。一维可复制 [频域信号 smoke](../configs/smoke_frequency_signal.yaml) 并替换 `loss` 段。

```yaml
loss:
  name: fft
  params:
    input_layout: signal # 二维图像填写 image
```

公共 Trainer 会通过 [loss_inputs](__init__.py) 传入完整的 [B,C,N] 或 [B,C,H,W] 网格。FFT Loss 仅变换时间轴或空间轴，使用完整未移位频谱与 `norm="ortho"`。均匀权重时，根据帕斯维尔定理，空间和频域残差的平方和相同。用相同的标量总数取均值后，损失值和梯度均与 MSE 等价。图像损失在训练量程下计算，日志中的对照列是 `train_mse`。频段评价独立由 `evaluation.frequency` 控制。

## 固定频段权重预检

用 [频段工具](../metrics/frequency_metrics.py) 按采样率或实际图像尺寸生成掩码，再将掩码各自乘以候选权重并相加。以下参数只用于一维预检。

```python
from losses.fft_loss import FFTLoss
from metrics.frequency_metrics import make_1d_frequency_masks

_, masks = make_1d_frequency_masks(128, 128.0, boundaries_hz=(10.0, 25.0))
band_weights = {"low": 1.0, "mid": 1.0, "high": 2.0}
raw_weight = sum(mask * band_weights[band] for band, mask in masks.items())
criterion = FFTLoss("signal", weight=raw_weight, mix=0.5)
```

二维使用 `make_2d_frequency_masks((H, W), boundaries=(1/3, 2/3))` 和 `FFTLoss("image", ...)`。此预检接口可作为 criterion 注入公共 Trainer。模块在完整频率网格上归一化权重，沿批次和通道广播。联合损失为 (1−λ)MSE + λLfreq，其中 `mix` 是 λ。

运行 `python -B -m unittest discover -s tests -p test_fft_equivalence.py -v` 检查等价性、固定权重和训练接入。正式参数与加权 YAML 接入见[接口约定](../docs/interface_spec.md#损失模块)。
