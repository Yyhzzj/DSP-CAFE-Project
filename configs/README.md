# 唯一配置结构

[小网络](smoke_tiny.yaml)和[官方模型](smoke_cafe.yaml)是可运行的 smoke 示例。字段按 experiment、data、model、training、loss、evaluation、output、device 划分，见[运行说明](../docs/training_smoke.md)。旧版配置请手工对照示例转换，加载器不会猜测缺失项。

## 五模型 smoke

复制[一维](smoke_frequency_signal.yaml)或[二维](smoke_frequency_image.yaml)示例，按[模型字段表](../models/README.md)整体替换 model 段。下面是二维 CAFE+ 测试示例，自动宽度为 2×88 + 30×2 = 236。

```yaml
model:
  name: cafe_plus
  input_dim: 2
  output_dim: 3
  params: {hidden_features: 0, hidden_layers: 1, rff_mapping_size: 88, rff_scale: 30.0, cheb_order: 30, num_branches: 3}
```

`hidden_features: 0` 仅适用于编码模型与官方适配器。表中的 auto 在 YAML 写成整数 0。支持层数的模型均允许 `hidden_layers: 0`，语义见[公共接口](../docs/interface_spec.md#模型模块)。[验收表](../experiments/B_model_tests/param_table.csv)中 MLP 为 4 层，其他主干为 1 层。实际正式预算待评审。

[5×7 矩形配置](experiments/smoke_rect_5x7.yaml)是可运行的合成图 smoke，默认 CPU，使用 `--device cuda` 可切换设备。另见[二维验证](../experiments/C_image_fitting/README.md)。

## 配对损失 smoke

[六份 CAFE+ 配置](experiments/fft/)分为 signal 与 image 两组，组内只变更 loss 段。MSE 使用空 params，fft 使用与 task_type 相同的 input_layout，fft_weighted 使用 band_weights 和 mix 并要求 evaluation.frequency。详见[损失说明](../losses/README.md)。示例使用已有模型预算、合成规则和五次更新，权重 1:1:2 及 mix=0.5 仅供验收。原 PR #4 的[官方适配器示例](experiments/fft_loss.yaml)单独保留，不混入公共模型配对。

```sh
python -B train.py --config configs/experiments/fft/signal_fft.yaml --device cpu
python -B train.py --config configs/experiments/fft/image_fft_weighted.yaml --device cuda
```

## 可选频域评价

公共 smoke 配置的 `data.data_id` 请避开 E5 专用前缀 `e5_`。即使关闭频域评价，公共 `train.py` 也会拒绝这些 ID。已有 E5 结果请使用[专用重放入口](../docs/training_smoke.md#e5-专用数据重放)。

在原有 evaluation 中添加 frequency 即可整套启用，一级字段仍为八段。以下为[一维 smoke](smoke_frequency_signal.yaml) 的候选值。

```yaml
evaluation:
  metrics: [mse, psnr]
  reference_peak: null
  frequency:
    boundaries: [10.0, 25.0]
    relative_energy_tol: 1.0e-12
```

- 缺省或 `frequency: null` 关闭频域评价。启用时上面两个子键均必填。不要添加 enabled、复制数据参数或将频段字段加入 metrics。
- 一维按 data.sample_rate_hz 计算 Hz，要求 0 < b1 < b2 < fs/2。[矩形 RGB 示例](smoke_frequency_image.yaml) 使用 `[0.3333333333333333, 0.6666666666666666]`，归一化径向频率要求 0 < b1 < b2 < 1。
- relative_energy_tol 是目标频带能量相对总能量的判定阈值，范围 [0,1)。只接受有限数值，布尔值、数值字符串、NaN、Inf 和多余键会被拒绝。上述边界和阈值不作为正式参数。

[正式模板](template.yaml)只供计划，待组内评审。正式接入时要先核实所需模型、损失与指标均已注册，补齐数据来源、配对配置和测试，确认所有 TODO 后，在 training_config.validate_config 中显式允许 formal 并为 formal 增加完整性检查；同时核对 train.prepare 的数据来源、输出路径和[协议](../docs/experiment_protocol.md)。禁止仅改 kind 绕过限制。
