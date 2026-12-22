
# 一维实验独立后处理使用说明

| 项目 | 内容 |
| --- | --- |
| 所属项目 | DSP-CAFE-Project |
| 负责人 | 何宣仪 |
| 模块版本 | v0.1 |
| 验证日期 | 2026-12-22 |
| 适用范围 | 一维信号拟合预实验及后续正式实验 |
| 状态 | 预实验验证完成，正式参数待统一确认 |

## 1. 模块定位

本模块实现一维信号拟合结果的独立离线分析。

研究问题、数学定义、公平对照原则及正式报告规划见
[一维正式实验结果分析协议](FORMAL_1D_ANALYSIS_PROTOCOL.md)。

本模块复用公共模型注册表、信号生成接口及频域评价模块，
不修改公共 Trainer，不执行优化器更新，不重新训练模型，
也不覆盖原始训练结果。

主要功能：

- 从已保存的 checkpoint 重放完整网格预测。
- 核验重放 MSE 与原始训练记录的一致性。
- 计算 MSE、NMSE、目标频率幅值、相位及复系数误差。
- 分解目标频点与非目标频点的残差贡献。
- 批量检查运行身份、分析状态及 best/last 一致性。
- 按模型、信号、检查点及随机种子汇总统计。
- 生成三类终点统计图表。

pilot 和 formal 分开分析，不混合统计。

## 2. 运行环境

复用项目公共 cafe_dsp 环境。

已验证环境：

- Python 3.11.18
- PyTorch 2.6.0+cu124
- NumPy 2.4.6
- NVIDIA GeForce RTX 4060 Laptop GPU
- Matplotlib 3.11.2

核心分析与统计不依赖 Matplotlib。

Matplotlib 仅用于自动绘图，是当前可选依赖。
未安装时绘图集成测试会跳过，其他测试不受影响。

Checkpoint 重放支持 CPU 和 CUDA。
建议优先使用与原始训练一致的设备进行重放。
不同设备之间可能存在浮点数值差异。

## 3. 文件结构

| 文件 | 功能 |
| --- | --- |
| analysis_core.py | 独立频谱分析数学核心 |
| replay_1d.py | 单个 checkpoint 重放与数值核验 |
| analyze_1d_results.py | 批量分析及结果审计 |
| summarize_1d_results.py | 多随机种子统计 |
| plot_1d_analysis.py | 统计结果自动绘图 |
| FORMAL_1D_ANALYSIS_PROTOCOL.md | 正式结果分析协议 v0.1 审查稿 |
| POSTPROCESS_1D.md | 本使用说明 |

对应测试文件位于项目 tests 目录：

- test_1d_analysis_core.py
- test_1d_statistics.py
- test_1d_postprocess_integration.py

## 4. 支持的实验数据与模型

### 4.1 一维目标信号

| Data ID | 频率 | 幅值 | 初相位 |
| --- | --- | --- | --- |
| signal_low_3hz_v1 | 3 Hz | 1.0 | 0 |
| signal_mix_3_15_40hz_v1 | 3、15、40 Hz | 1.0、0.5、0.3 | 均为 0 |

统一采样配置：

- 采样点数：1024。
- 采样率：1024 Hz。
- 真实时间：t[n] = n / fs。
- 采样区间：[0, 1) s。
- DFT 频率分辨率：1 Hz。
- 当前候选频段边界：10 Hz、25 Hz。

信号生成复用公共 signal_data.py。
实际频域评价参数从已保存的训练配置读取。

### 4.2 五种对照模型

| 注册名称 | 模型名称 |
| --- | --- |
| mlp | MLP |
| rff | RFF |
| rff_chebyshev | RFF-Chebyshev |
| cafe | CAFE |
| cafe_plus | CAFE+ |

模型参数从原始 config.yaml 读取，
不在后处理阶段重新指定模型规模。

## 5. 输入文件与运行身份

每个待分析运行目录应保留：

- config.yaml
- summary.json
- metrics.csv
- environment.json
- best_model.pth
- last_model.pth

批量分析使用已审核的运行汇总 CSV，
通过其中的运行身份及 result_path 定位原始目录。

在分析来自其他电脑的运行结果之前，
应先完成压缩包完整性及 SHA256 校验。

禁止根据目录名称或修改时间，
随意选择某次运行替代任务清单指定的结果。

仅重放可信来源、完成完整性核验的 checkpoint。

## 6. 单个 checkpoint 重放

在项目根目录执行。

下例使用实际已完成的 CAFE+ 混合信号预实验。
如目录不同，应替换成对应的真实 result_path。

```powershell
$run = "results/gpu_jobs/he/p1_mix_cp/777cf55b28c1/pilot/20261222-044536Z_pilot_signal_cafe_plus_signal_mix_3_15_40hz_v1_mse_s42_p1_mix_aaf10f6b"

New-Item -ItemType Directory `
    -Path "results/postprocess_example" `
    -Force | Out-Null

python -B -m experiments.E_frequency_analysis.replay_1d `
    --run-dir "$run" `
    --checkpoint last `
    --device cuda `
    --phase-min-relative-amplitude 1e-8 `
    --mse-rtol 1e-6 `
    --mse-atol 1e-12 `
    --output results/postprocess_example/replay.json
```

参数说明：

| 参数 | 含义 |
| --- | --- |
| run-dir | 原始运行目录 |
| checkpoint | best 或 last |
| device | 重放设备，cpu 或 cuda |
| phase-min-relative-amplitude | 相位有效性所需的最小相对幅值 |
| mse-rtol | 重放误差比较的相对容差 |
| mse-atol | 重放误差比较的绝对容差 |
| output | 重放分析 JSON 输出路径 |

上述阈值为当前验证示例，不代表正式实验冻结参数。

输出包含实际重放设备、运行身份、
checkpoint SHA256、配置 SHA256、重放误差核验、
频谱恢复指标及残差分解结果。

只有重放核验通过的检查点才能进入已通过的后处理统计。

## 7. 批量结果分析

输入为已审核的运行汇总 CSV。

以下命令假设汇总文件放在：

results/pilot_review/pilot_v1_he_summary.csv

如果实际位置不同，必须替换为真实路径。

```powershell
$summary = "results/pilot_review/pilot_v1_he_summary.csv"

if (-not (Test-Path -LiteralPath $summary)) {
    throw "Summary CSV not found"
}

python -B -m experiments.E_frequency_analysis.analyze_1d_results `
    --summary "$summary" `
    --output-dir results/postprocess_example/analysis `
    --device cuda `
    --phase-min-relative-amplitude 1e-8 `
    --mse-rtol 1e-6 `
    --mse-atol 1e-12 `
    --numeric-atol 1e-12
```

numeric-atol 为独立数值核验的绝对容差。
示例中的容差需在正式分析前由团队统一确认。

批量分析分别处理 best 和 last checkpoint。

主要输出文件：

| 文件 | 内容 |
| --- | --- |
| run_level_metrics.csv | 各运行及检查点的整体和残差指标 |
| target_frequency_recovery.csv | 逐目标频点幅值、相位及复系数误差 |
| analysis_audit.csv | 各检查点的分析验收状态 |
| checkpoint_pair_checks.csv | best/last 配对及一致性核验 |

原始训练日志及权重保持不变。

如出现身份不一致、重放失败或配对核验失败，
应检查原始运行、数据定义、配置和 checkpoint，
不得为通过检查而手工修改原始指标。

## 8. 多随机种子统计

### 8.1 Pilot 单种子统计

当前真实一维预实验包含 seed 42，
共五种模型、两种信号、十次训练。

```powershell
python -B -m experiments.E_frequency_analysis.summarize_1d_results `
    --input-dir results/postprocess_example/analysis `
    --output-dir results/postprocess_example/statistics `
    --kind pilot `
    --seeds 42
```

### 8.2 Formal 三种子统计

以下命令仅作为后续正式数据分析示例，
不启动正式训练。

```powershell
python -B -m experiments.E_frequency_analysis.summarize_1d_results `
    --input-dir results/formal_1d/analysis `
    --output-dir results/formal_1d/statistics `
    --kind formal `
    --seeds 42 43 44
```

正式种子列表以冻结后的实验协议为准。

主要输出：

- group_statistics.csv
- frequency_statistics.csv

统计规则：

1. 按模型、数据 ID、检查点及指标分别汇总。
2. 逐随机种子计算指标，不先平均预测。
3. 均值使用有效样本计算。
4. 样本标准差使用 ddof=1。
5. 有效样本不足两个时，标准差未定义。
6. 区分缺失运行与指标本身未定义。
7. 保留实际有效样本数、缺失种子及完整性状态。
8. 不将缺失指标或未定义指标填充为零。
9. 不将验收失败的检查点混入有效统计。

Pilot 单种子结果不能用于估计跨种子稳定性。

## 9. 自动绘图

绘图依赖 Matplotlib。

```powershell
python -B -m experiments.E_frequency_analysis.plot_1d_analysis `
    --input-dir results/postprocess_example/statistics `
    --output-dir results/postprocess_example/figures `
    --kind pilot `
    --checkpoint last
```

生成三类图表：

1. 整体 MSE 对比。
2. 目标频点与非目标频点残差贡献。
3. 目标频率幅值及相位恢复误差。

默认分析建议使用 last checkpoint，
best checkpoint 作为补充结果单独展示。

对于单种子结果，不绘制样本标准差误差棒。

对数坐标中的零值及未定义指标单独标记，
不对原始数值进行人为替换。

若样本均值减去标准差后为非正数，
对数轴图表仅显示可绘制的上侧标准差，
并注明这一处理。

## 10. 主要指标定义

### 10.1 整体误差

- MSE：完整网格预测与目标之间的均方误差。
- NMSE：MSE 除以实际目标信号均方能量。
- Parseval error：时域与频域均方误差的一致性误差。

### 10.2 频段指标

频段误差采用公共频域评价模块定义：

- freq_error：频段内部频点平均谱误差。
- mse_contribution：该频段对整体 MSE 的贡献。
- error_share：该频段残差占总残差的比例。
- relative_energy_error：频段残差相对于该段目标能量的比值。

三个频段的 mse_contribution 可以直接相加。

三个频段的 freq_error 使用不同分母，
不可直接相加。

低频单正弦目标的中、高频目标能量近零，
对应相对能量误差未定义，
不能将未定义值解释为零误差。

### 10.3 目标频率恢复

逐实际目标频点计算：

- target_amplitude
- predicted_amplitude
- amplitude_ratio
- amplitude_relative_error
- target_phase_rad
- predicted_phase_rad
- phase_valid
- signed_phase_error_rad
- phase_error_rad
- phase_error_deg
- complex_relative_error

相位以正弦初相为参考，
采用环绕相位差。

预测幅值不足以可靠定义相位时，
按相位有效性阈值保留无效标记。

### 10.4 目标与非目标残差分解

完整双边 FFT 中，
实际目标的正、负频点共同组成目标频点集合。

target_frequency_mse_contribution：
目标频点上的残差 MSE 贡献。

off_target_mse_contribution：
其余频点上的残差 MSE 贡献。

两者之和应等于整体频域 MSE。

off_target_prediction_mean_square 与非目标残差
并非严格相同概念，
因为 float32 目标可能存在极小的带外数值能量。

完整数学推导见正式结果分析协议。

## 11. 测试命令

```powershell
python -B -m unittest discover -s tests -p test_1d_analysis_core.py -v

python -B -m unittest discover -s tests -p test_1d_statistics.py -v

python -B -m unittest discover -s tests -p test_1d_postprocess_integration.py -v
```

公共全量回归：

```powershell
python -B -m unittest discover -s tests -v
```

单元测试和模拟多种子集成测试不执行真实训练。
公共全量测试包含项目原有的训练与设备预检。

## 12. 实际验证记录

验证所用原始 pilot 训练对应的实际 Git commit：

9568a547e38abd05a06d2b04d192053cb6c6312e

预实验设置：

- 五种模型、两种信号、seed 42。
- 500 次优化器更新。
- Adam，固定学习率 0.001。
- MSE 损失。
- CUDA 设备。
- 每 100 步记录一次，包含初始和最终评价。

实际验收结果：

| 验收项目 | 结果 |
| --- | --- |
| 原始 GPU 训练 | 10/10 成功 |
| 真实 checkpoint 重放 | 20/20 通过 |
| float32 MSE 精确重放 | 20/20 一致 |
| best/last 同步数一致性 | 10/10 通过 |
| 目标频点恢复记录 | 40 条 |
| 单种子运行指标统计 | 180 条 |
| 单种子频点指标统计 | 160 条 |
| 不完整运行指标组 | 0 |
| 数学核心测试 | 14/14 通过 |
| 统计测试 | 10/10 通过 |
| 后处理集成测试 | 7/7 通过 |
| 可选绘图依赖兼容性 | 通过 |
| 模拟三种子统计及绘图 | 通过 |

模拟三种子测试仅使用临时合成记录，
不代表已经完成三种子正式训练。

## 13. 初步观察与结果解释

本轮单种子、500 步预实验观察到：

1. MLP 在混合信号上表现出较明显的低频优先拟合现象。
2. 四种带编码模型均能够有效恢复目标频率。
3. RFF 在本轮简单一维信号上的最终 MSE 最低。
4. CAFE 和 CAFE+ 的剩余误差主要来自非目标频点。
5. CAFE+ 相比 CAFE 的误差有所降低，
   但尚不能据此证明 Chebyshev 模块的独立因果贡献。

这些结果是预实验观察，不是正式模型排名。

非目标残差占比高也不一定意味着绝对残差大，
需要结合绝对 MSE、目标频率恢复和非目标残差共同分析。

## 14. 已知限制及后续事项

- 尚未使用真实的三种子正式训练结果验证整体稳定性。
- 相位有效性阈值、重放容差、收敛判定阈值待统一确认。
- 6000 步、固定学习率 0.001 仍为正式候选参数。
- 本模块目前自动生成三类终点统计图表。
- 既有 pilot 整体收敛、分频段收敛及频谱偏置曲线
  已基于真实训练日志另行生成。
- 正式多种子收敛曲线、完整时域拟合图和逐频谱图
  仍需根据最终报告需求整理。
- 不包含 FFT Loss、二维图像实验及额外机制训练。
- 不扩大已约定的五模型乘两信号乘三种子训练规模。

正式训练任务仍由团队负责人统一生成配置与登记。

## 15. 归档原则

原始训练结果、权重及完整实验包保留在本地或组内共享网盘。

Git 仓库仅提交分析源代码、测试、协议及使用说明。
分析 CSV 和图表如需共享，应遵循公共结果归档规范。

不得提交模型权重、大型中间文件、私人路径、
受限网盘链接或凭据信息。

任何失败记录不得静默删除或通过修改结果强制通过验收。
