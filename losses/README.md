# 损失接入

## 均匀权重 FFT Loss

现成的 [二维 CAFE+ smoke](../configs/experiments/fft_loss.yaml) 可通过 `python -B train.py --config configs/experiments/fft_loss.yaml --device cpu` 运行。此例使用官方适配器。一维可复制 [频域信号 smoke](../configs/smoke_frequency_signal.yaml) 并替换 `loss` 段。

```yaml
loss:
  name: fft
  params:
    input_layout: signal # 二维图像填写 image
```

公共 Trainer 会通过 [loss_inputs](__init__.py) 传入完整的 [B,C,N] 或 [B,C,H,W] 网格。FFT Loss 仅变换时间轴或空间轴，使用完整未移位频谱与 `norm="ortho"`。均匀权重时，根据帕斯维尔定理，空间和频域残差的平方和相同。用相同的标量总数取均值后，损失值和梯度均与 MSE 等价。图像损失在训练量程下计算，日志中的对照列是 `train_mse`。频段评价独立由 `evaluation.frequency` 控制。

## 固定频段权重预检

加权配置在 `loss.params` 写入三个频段权重和 `mix`，沿用 `evaluation.frequency.boundaries`。以下为一维预检示例。二维预检将边界改为 `[0.3333333333333333, 0.6666666666666666]`。

```yaml
loss:
  name: fft_weighted
  params:
    band_weights: {low: 1.0, mid: 1.0, high: 2.0}
    mix: 0.5
evaluation:
  metrics: [mse, psnr]
  reference_peak: null
  frequency:
    boundaries: [10.0, 25.0]
    relative_energy_tol: 1.0e-12
```

损失工厂按任务读取一维的 `data.n`、`data.sample_rate_hz` 或二维的 `data.grid_shape`，复用[频段工具](../metrics/frequency_metrics.py)在 CPU 生成掩码。权重须为有限非负数，实际网格上至少有一个频点的权重大于零。模块在完整 FFT 网格上将权重归一到均值 1，并沿批次和通道广播。联合损失为 (1−λ)MSE + λLfreq，其中 `mix` 是 λ，范围 [0,1]。

公共入口已接通。直接运行[六份 CAFE+ 配对配置](../configs/experiments/fft/)，无需手工注入 criterion。旧的 `build_loss("mse", {})` 调用保持有效。入口校验和工厂使用同一组关键字参数。

```python
from losses import build_loss, validate_loss

context = dict(
    task_type=config["experiment"]["task_type"],
    data=config["data"],
    evaluation=config["evaluation"],
)
validate_loss(**config["loss"], **context)
criterion = build_loss(**config["loss"], **context).to(device)
```

运行 `python -B -m unittest discover -s tests -p "test_*fft*.py" -v` 检查等价性、参数校验和加权训练。正式参数由组内确认。
