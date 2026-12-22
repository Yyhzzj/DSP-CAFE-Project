# E_frequency_analysis

何宣仪 负责一维频率实验、频谱分析和评价指标，使用 feature/frequency-metrics 分支。

一维信号生成见 [build_1d_signals.py](build_1d_signals.py)。[频域评价](../../metrics/README.md)已接入公共 Trainer，示例见[配置说明](../../configs/README.md)。E5 结果请从[专用入口](E5_REPLAY.md)重放，历史脚本的迁移仍待协调。

五种基线可通过 [feature_names 和 forward_with_features](../../docs/interface_spec.md#模型模块)读取可用层。频率轴使用真实采样率。正式边界及实验参数按[实验协议](../../docs/experiment_protocol.md)另行确认。


## 一维正式信号与结果分析

- [正式信号定义及数值验证](FORMAL_SIGNALS.md)
- [一维正式实验结果分析协议 v0.1](FORMAL_1D_ANALYSIS_PROTOCOL.md)
- [独立后处理使用说明](POSTPROCESS_1D.md)

独立后处理模块包含 `analysis_core.py`、`replay_1d.py`、
`analyze_1d_results.py`、`summarize_1d_results.py`
及 `plot_1d_analysis.py`。

支持已保存 checkpoint 重放、频谱恢复分析、
目标与非目标残差分解、多随机种子统计及自动绘图。

已使用五模型、两种信号、seed 42 的十组预实验结果完成验证。
三种子统计及绘图另通过模拟数据集成测试验证。

后处理不修改公共 Trainer，不执行重新训练。
正式实验参数及 GPU 任务由团队统一确认与登记。
