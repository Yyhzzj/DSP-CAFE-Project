# 正式一维训练轨迹分析 v1

本模块从 F10.5.2 和 F10.5.6 实际运行的临时命令整理而来。不执行训练，不修改公共 Trainer、冻结参数、原始记录或原有结果。仅适用于 be1db551e01d3e2f3be484f5676047366ba68151 正式一维训练队列。

## 输入与输出

- 输入：原始训练目录、正式冻结参数 JSON、原始 manifest 和 summary、30 个 metrics.csv；分析阶段读取已汇总的 history CSV 和同一 summary。
- 提取核验：manifest/summary SHA256、任务集合、模型/信号/种子组合、初始散列、Git 身份、61 个记录点、最佳与末步 MSE。
- 提取输出：formal_1d_history.csv（1830行）、formal_1d_history_audit.csv（30行）。
- 分析输出：band_convergence_steps.csv（90行）、best_last_stability.csv（30行）、resource_statistics.csv（5行）、三张轨迹图。
- 每次运行使用全新输出目录，已存在的目录拒绝覆盖。失败时保留已有输出，不将不完整目录当作验收成功。

## 统计定义

首次达到相对残差能量 <= 0.01 的实际评价步作为辅助收敛指标；不插值，不声称此后永久收敛。无目标能量的频段保留 UNDEFINED，未达到为 NOT_REACHED，不填零。整体收敛图粗线为逐评价点的三个种子算术平均，细线为各种子。对数图中零值不绘制，CSV 数值不变。

稳定性：best 为首次取得日志最小 MSE 的评价点；post_best_peak 在包含 best 点的后续日志中取最大值（并列取首次）；best 为零时 last/best 未定义。尖峰仅代表记录点观测情况，不推断中间未记录的步数。资源统计以每个模型跨两种信号的六次运行计量：训练与评价 elapsed_time 的均值和样本标准差（ddof=1），PyTorch 峰值已分配及保留显存以 MiB（1024² bytes）计。

## 本地复现（PowerShell）

从新分支项目根目录运行。依赖 Python、NumPy、Matplotlib，沿用 cafe_dsp 环境。正式训练保留在独立目录。以下命令只做离线分析：

```powershell
$source = "E:\DSP\cafe-f1"
$params = Join-Path $source "results\formal_analysis_v1\formal_1d_analysis_params_v1.json"
$check = Join-Path $source ("results\formal_analysis_recheck_" + [guid]::NewGuid().ToString("N"))

python -B -m unittest discover -s tests -p test_1d_trajectory_analysis.py -v
python -B -m experiments.E_frequency_analysis.collect_1d_history --project-root $source --params $params --output-dir "$check\trajectories"
python -B -m experiments.E_frequency_analysis.analyze_1d_trajectories --project-root $source --params $params --history "$check\trajectories\formal_1d_history.csv" --output-dir "$check\trajectory_analysis"
```

任何非零退出码都应停止。分别比较新旧两份轨迹 CSV 与三份统计 CSV；同一输入与环境应一致。PNG 可受字体、Matplotlib 版本和平台影响，不要求跨环境字节一致；相同环境下可比较散列，并检查曲线含义、坐标及图例。

## 验证状态

整理阶段使用上传的真实 summary 及1830条历史记录，在同一隔离环境下分别执行原始 F10.5.6 命令和新模块，三份 CSV 与三张 PNG 均逐字节一致。此处使用根据冻结记录构造的测试参数副本，正式 JSON 原件仍需在本机读取。11项新增合成测试通过，包含完整30组模拟的提取测试；未使用模拟数据生成正式实验结果。因原始30个 metrics.csv 未直接提供，真实提取和旧轨迹审计 SHA256 一致性、公共全量测试仍需在正式训练机器验证后才算完成。

正式冻结 MD/JSON 应从原归档直接复制，保持散列，不重新生成。正式输入和权重留在共享空间，不提交仓库。该整理分支的代码版本不替换原始训练版本，也不修改冻结记录中的历史分析提交。

## 本机正式结果复现最终验收

2026-12-22，在原正式训练机器及 cafe_dsp 环境中，
使用独立代码归档分支重新执行轨迹提取和后处理。

验收结果：

| 项目 | 实际结果 |
|---|---|
| 正式训练记录 | 30/30 |
| 每组评价点 | 61 |
| 总评价记录 | 1830 |
| 重复记录 | 0 |
| 轨迹审计失败 | 0 |
| 收敛性记录 | 90 |
| 稳定性记录 | 30 |
| 资源统计 | 5 |
| CSV SHA256一致性 | 5/5 |
| PNG SHA256一致性 | 3/3 |
| 新增专项测试 | 11/11 |

8个重新生成的结果文件均与原始文件逐字节一致。

本次仅进行离线结果复现，未重新训练，
未改变模型参数、训练协议或冻结分析阈值。
