# 双机预实验 v1 · 不进入正式排名

本分支基于 PR #9。原始双机交接按原版本 d702d1d 和私下交换的两个包完成，保留原始克隆与结果，不用 pilot 替代。为避免误跑，pilot 使用独立清单；默认 experiments/gpu_jobs.csv 中的历史任务仍须使用其固定版本，禁止在此分支直接跑默认队列。

## 蔡雨含 · 已登记的二维预实验

[独立清单](../experiments/pilot_v1_cai.csv)固定代码、输入校验值和初始权重。每项用新 ID，命令在本项目根目录和现有 cafe_dsp 环境运行。

```powershell
python -B scripts/check_project.py
python -B scripts/check_data.py --data-id p1_upstream04
python -B scripts/run_gpu_jobs.py --runner cai --device cuda --jobs experiments/pilot_v1_cai.csv --dry-run
python -B scripts/run_gpu_jobs.py --runner cai --device cuda --jobs experiments/pilot_v1_cai.csv
```

只做两组各七个单图短程任务。上游示例 04.png 在本机使用，来源为固定子模块内的 512×512 图，映射到论文图片 ID 和分发授权未确认，不传原图或衍生图到公共仓库。256 双线性缩放、512 原尺寸，两档均为 RGB、完整网格。五模型 MSE 组按 B 组 param_table.csv 计数，MLP 深度 4，其余主干深度 1；四个编码模型比较 Chebyshev 与乘积块两因素，宽度随预算变动。每档 CAFE+ MSE 只跑一次，另两项只换 fft 与 fft_weighted。按同组 pair_key 和冻结矩阵在内的初始散列核对。

[配置](../configs/pilot_v1/)统一取 seed 42、Adam 0.001、二维余弦到 0、裁剪 1、300 次更新、每 25 步评价。二维半径切点 1/3、2/3；加权取 1:1:2，mix 0.5，仅为预实验。报告同一步评价 MSE、PSNR、三段贡献、最优步与训练曲线。无权 FFT 在相同权重下与 train_mse 等价，独立训练轨迹可能因浮点差累积而不同。论文对照和正式设置待王添悦及全组确认。

## 何宣仪 · 一维仅配置，尚未开放执行

low 和 mix 各五份 YAML，固定学习率 0.001、Adam、MSE、无调度、暂不裁剪、seed 42、500 步、每 100 步记录。1024 点，1024 Hz，真实时间 n/fs，不含 1 秒端点。分界 10/25 Hz。p1_low 与 p1_mix 只是接口占位。须由何宣仪提供生成模块与数值测试，确认数据 ID、相位和幅值后，由集成方接入 prepare、清单校验和快照。当前 prepare 明确报错，禁止回落到 1 Hz 示例，未登记 he 可执行任务。旧 E5/E6 保留专用入口。

正式候选为两信号 × 五模型 × 42/43/44 三种子，共 30 项，6000 次更新尚待收敛证据。等能控制与层间机制分析单列。公共评价提供整体 MSE 和频段指标；目标峰幅相、残差谱、跨种子聚合及中间层离线分析需另接。待生成模块合入后先提交代码和测试，再以新固定提交和独立任务 ID 登记一维队列。

## 结果与限制

smoke 保留原有检查；pilot 限定输入、频域评价和检查点，最多 500 步。formal 仍禁止。批量输出在 results/gpu_jobs/运行者/任务/尝试/pilot/run_id/，job.json 和 receipt.json 在尝试根。summary 的 elapsed_time 为训练与评价，wall_time 含循环内写盘，CUDA 记录 fit 期间 peak_allocated_bytes 和 peak_reserved_bytes，CPU 为空。metrics.csv 保存数值曲线，保留 best、last 和最佳时刻图像。按精确尝试目录使用 collect_results.py，按实际 result_path 使用 pack_result.py。归档私下交接，不上传本地状态、受限链接或未授权图像。预实验不可改标签充当正式数据。
