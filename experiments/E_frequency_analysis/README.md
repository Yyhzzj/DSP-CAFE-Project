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

## 正式一维实验轨迹分析与可复现性验收

- [正式分析阈值冻结记录 v1](FORMAL_1D_ANALYSIS_FREEZE_v1.md)
- [正式冻结参数 JSON](formal_1d_analysis_params_v1.json)
- [正式训练轨迹分析与复现说明](FORMAL_1D_TRAJECTORY.md)

新增模块：

- `collect_1d_history.py`：完整训练轨迹提取与审计。
- `analyze_1d_trajectories.py`：分频段收敛、best/last 稳定性、资源统计及绘图。
- `formal_trajectory_common.py`：正式实验身份和冻结参数校验。

基于固定提交 be1db551e01d3e2f3be484f5676047366ba68151
完成五模型、两种信号及三个随机种子的30组正式实验分析。

真实数据复现验收：

- 30组训练记录及1830个评价点全部通过核验。
- 90条频段收敛记录、30条稳定性记录、5组资源统计成功生成。
- 重构前后5份CSV和3张PNG的SHA256完全一致。
- 11项新增专项测试全部通过。

本模块仅执行离线结果分析，不启动训练，
不修改公共Trainer，不覆盖原始实验记录。
正式训练权重及完整结果存放于团队共享空间。
