# 评价接入

[统一入口](__init__.py)为 evaluate。何宣仪在本目录新增分析函数，核对采样元数据、频带及归约规则后再接入。当前低中高频误差留空，主动请求会报未注册。训练目标 loss 由 Trainer 调用实际 criterion 单独记录。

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

13 项频域评价单元测试及公共框架回归测试通过。
一维、二维 Trainer 集成预检通过。
正式频段边界及公共训练框架接入待全组确认。
