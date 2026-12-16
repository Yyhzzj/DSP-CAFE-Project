# 唯一配置结构

[小网络](smoke_tiny.yaml)和[官方模型](smoke_cafe.yaml)是可运行的 smoke 示例。字段按 experiment、data、model、training、loss、evaluation、output、device 划分，见[运行说明](../docs/training_smoke.md)。旧版配置请手工对照示例转换，加载器不会猜测缺失项。

[正式模板](template.yaml)只供计划，待组内评审。正式接入时要先注册模型、损失与指标，补齐数据来源、配对配置和测试，确认所有 TODO 后，在 training_config.validate_config 中显式允许 formal 并为 formal 增加完整性检查；同时核对 train.prepare 的数据来源、输出路径和[协议](../docs/experiment_protocol.md)。禁止仅改 kind 绕过限制。
