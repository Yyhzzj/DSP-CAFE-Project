# 唯一配置结构

[小网络](smoke_tiny.yaml)和[官方模型](smoke_cafe.yaml)是可运行的 smoke 示例。字段按 experiment、data、model、training、loss、evaluation、output、device 划分，见[运行说明](../docs/training_smoke.md)。旧版配置请手工对照示例转换，加载器不会猜测缺失项。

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

[正式模板](template.yaml)只供计划，待组内评审。正式接入时要先注册模型、损失与指标，补齐数据来源、配对配置和测试，确认所有 TODO 后，在 training_config.validate_config 中显式允许 formal 并为 formal 增加完整性检查；同时核对 train.prepare 的数据来源、输出路径和[协议](../docs/experiment_protocol.md)。禁止仅改 kind 绕过限制。
