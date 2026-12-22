# 双机预实验 v1 · 不进入正式排名

本分支基于 PR #9。**此版只执行 he 的 10 项。** 二维任务已在 feature/paired-pilot 的 ff18cff 完成，保留下方历史说明。当前 Python 已变化，禁止在此版重跑旧固定任务。原始双机交接按原版本 d702d1d 和私下交换的两个包完成，保留原始克隆与结果，不用 pilot 替代。为避免误跑，pilot 使用独立清单；默认 experiments/gpu_jobs.csv 中的历史任务仍须使用其固定版本，禁止在此分支直接跑默认队列。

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

## 何宣仪 · 一维 10 项预实验

low 和 mix 各五份 YAML，固定学习率 0.001、Adam、MSE、无调度、暂不裁剪、seed 42、500 步、每 100 步记录。1024 点，1024 Hz，真实时间 n/fs，不含 1 秒端点。分界 10/25 Hz。使用[何宣仪原模块](../signal_data.py)的 signal_low_3hz_v1 和 signal_mix_3_15_40hz_v1。公共入口直接调用 make_1d_signal，源文件和原测试与 2634a7c 一致。旧 E5/E6 保留专用入口。本次不含等能、FFT 或额外种子。

[队列](../experiments/pilot_v1_he.csv)固定代码提交 80a7cd6，实际检出包含本清单的 feature/signal-pilot 交付版本。使用独立短路径、cafe_dsp、干净工作区和已初始化子模块。从项目根目录逐行运行，出错即停。确认输出 10 条 PLAN，均为 p1_low 或 p1_mix 后再运行最后一行。只在何宣仪机器执行。

```powershell
python -B scripts/check_project.py
python -B scripts/check_data.py --data-id signal_low_3hz_v1
python -B scripts/check_data.py --data-id signal_mix_3_15_40hz_v1
python -B -m unittest discover -s tests -p test_signal_data.py -v
python -B scripts/run_gpu_jobs.py --runner he --jobs experiments/pilot_v1_he.csv --device cuda --dry-run
python -B scripts/run_gpu_jobs.py --runner he --jobs experiments/pilot_v1_he.csv --device cuda
```

汇总时仅选本轮 p1 目录。确认 10 行 completed，均 500 步，PSNR 无峰值留空。失败先核查 worker.log 和对应 job.json，使用同一清单追加 --job-id 和 --retry-failed，勿删除状态或改用 smoke。原始结果先保留本机。

```powershell
$roots = @()
Import-Csv experiments/pilot_v1_he.csv -Encoding UTF8 | ForEach-Object { $roots += @('--root', "results/gpu_jobs/he/$($_.job_id)") }
python -B scripts/collect_results.py @roots
```

正式候选为两信号 × 五模型 × 42/43/44 三种子，共 30 项，6000 次更新尚待收敛证据。等能控制与层间机制分析单列。公共评价提供整体 MSE 和频段指标；目标峰幅相、残差谱、跨种子聚合及中间层离线分析需另接。正式任务必须待全组批准后另行登记。

## 结果与限制

smoke 保留原有检查；pilot 限定输入、频域评价和检查点，最多 500 步。formal 仍禁止。批量输出在 results/gpu_jobs/运行者/任务/尝试/pilot/run_id/，job.json 和 receipt.json 在尝试根。summary 的 elapsed_time 为训练与评价，wall_time 含循环内写盘，CUDA 记录 fit 期间 peak_allocated_bytes 和 peak_reserved_bytes，CPU 为空。metrics.csv 保存数值曲线，保留 best、last 和最佳时刻图像。按精确尝试目录使用 collect_results.py，按实际 result_path 使用 pack_result.py。归档私下交接，不上传本地状态、受限链接或未授权图像。预实验不可改标签充当正式数据。
