# A · 公共框架集成验收

## 双机 GPU 与 Google Drive 交接（待实测）

按[两位运行者操作清单](../../docs/dual_gpu_handoff.md)分机执行，使用[交接验收表](dual_gpu_handoff.md)记录证据。下文单机验收的历史 run_id 和 ZIP 均不能计入本轮。

## FFT Loss 公共入口与 GPU 工作流

基于 PR #7 合并提交 `289714f`，集成郭旭娇 PR #4 的 `572f198`、`12922b2`。验收固定代码 `faf253bf900594dd5a9029730c9ee2fc550e34c7`。Windows、Python 3.11.18、PyTorch 2.6.0+cu124、RTX 4060 Laptop GPU。全量 153 项通过，含 PR #4 的 12 项与新增 6 项，0 跳过。仅做 smoke。

```sh
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s tests -p "test_*fft*.py" -v
python -B scripts/run_gpu_jobs.py --runner cai --device cuda --dry-run
python -B scripts/run_gpu_jobs.py --runner he --device cuda --dry-run
```

历史复验须按[批量指南](../../docs/gpu_workflow.md)指定对应 FFT 任务的 `--job-id`，勿直接对整份队列去掉 dry-run。此次使用 `--jobs` 传入两份本地清单，配置、固定版本、预期散列与新登记的六条共享示例相同。CPU 任务前缀 check_cpu_fft，CUDA 前缀 smoke_fft，维度为 sig/img，损失后缀为 mse/fft/fft_weighted。共享清单使用独立的 1d/2d ID 和组名，避免本地验收占用成员任务。两位运行者代号在同一台机器模拟。未验证双机、Linux、云端传输或正式数据。

- [12 组结果](fft_integration.csv)由 collect_results.py 生成，在末尾补入 summary 的最佳及末步 loss、train_mse 和 ZIP 的 SHA256。配置见[一维与二维三损失矩阵](../../configs/experiments/fft/)。每组更新 5 步，评价步 0、2、4、5。四个配对组均有相同组内 pair_key 和初始化散列，三个 config_key 互异。实际更换配置、冲突散列、错误历史预期均被拦截。单独传给 CUDA 子进程错误散列，在 fit 前失败。
- 各评价点无权 FFT 与 train_mse 最大绝对差 1.20e-7 以内。四个配对组中，两个等价目标的末步 train_mse 均一致。单测另以双精度残差和逆变换核对预测与模型参数梯度。加权 loss 与 train_mse 分列，不能用不同优化目标的数值判断效果。
- 重载 24 份最佳及末步权重，复算 loss、train_mse 与 frequency_mse。验证 12 张 RGB 输出图。12 份 ZIP 逐文件核对，解压后重跑 collect_results.py。最佳与末步共 432 个频域字段均与原记录相符，含 24 个空值。ZIP 与权重仅保留本地，如需手动共享，使用已有 05_Integration/fft_loss。

## PR #7 历史校验与频域汇总复测

本轮使用 `985d0def4cd69aa0966ee664a3a02235312c1c04`，全量单元测试 135 项通过，0 跳过。原始记录及其任务版本保留在下节。当时的示例任务使用 v2 后缀，旧示例标为 superseded。

[复测 CSV](gpu_workflow_review.csv)来自本机模拟的两位运行者，使用临时清单和独立的 `review7_<设备>_<任务>` ID。用现有 smoke_frequency_signal.yaml 和 smoke_frequency_image.yaml，分别在 CPU、CUDA 通过批量入口完成 TinyMLP + MSE 的 5 步训练。未改动正式参数。

- 以同一 ID 重新预检，哈希吻合时跳过。分别篡改临时清单的 data_sha256 和 initial_state_sha256 均在调度前拒绝。
- 用 pack_result.py 将四个结果打包至临时的 `05_Integration/gpu_workflow`，解压后重新汇总。四个 run_id 均一致，最佳与末步共 144 个频域字段值（含空值）与原始 summary.json 一致。保留旧列顺序，另用原始三次成功和一次失败记录验证旧格式读取。未向云端上传。
- 复测使用同一台 Windows 电脑。命令与目录说明见[GPU 协作指南](../../docs/gpu_workflow.md)。

## GPU 协作 smoke 首轮验收

基于 PR #6 合并提交 `d782d31`，脚本固定为 `41cba8b82e2fae19966b347196af6fbccfa9bd13`。Windows、Python 3.11.18、PyTorch 2.6.0+cu124、RTX 4060 Laptop GPU。113 项基线和 12 项新增测试通过，跳过 0 项。命令见[协作说明](../../docs/gpu_workflow.md)及[测试说明](../../tests/README.md)。

[独立汇总](gpu_workflow_smoke.csv)保留 4 次尝试。用示例清单的本地副本，将任务和组前缀从 smoke 改成 check，避免消耗示例任务。以下两种运行者代号都在本机模拟。未使用第二台实体 GPU、Linux 或真实网盘。

- cai 的两条相同 official_cafe 图像配置各运行 5 步 CUDA。重复提示保留，两项均执行。初始状态哈希相同，run_id 不同，末步 MSE 均为 0.06512448。再次指定成功 ID 会跳过。
- he 的一维配置先故意指定 64 个零作为预期哈希，训练前拒绝并留下 failed 行。默认跳过该失败项。恢复原始测试配置并显式重试，CPU 完成 5 步，末步 MSE 为 0.75092661，PSNR 为空，原因 no_reference_peak。
- 三份成功结果经 pack_result.py 在本地打包。重新解压后用 collect_results.py 汇总，三个 run_id 与源记录一致。未提交 ZIP、模型权重和实时状态。所有数值仅验证基础设施。

## 五模型及二维图像

本轮基线为 PR #5 合并后的 `ccfbf6e`，官方 CAFE 固定在 `e4bfb3309f81f7400a6dc18f8e38d464867c9fba`。在仓库根目录使用 cafe_dsp（Python 3.11.18、torch 2.6.0+cu124、RTX 4060 Laptop GPU）运行。

```sh
python -B -m unittest discover -s tests -v
python -B experiments/B_model_tests/verify_parity.py
python -B experiments/A_integration/verify_models.py
python -B experiments/C_image_fitting/verify_rectangular_and_range.py
python -B experiments/C_image_fitting/verify_best_reconstruction_and_paired.py
```

全量单元测试 113 项通过，0 跳过。后四条是独立验证。原始同权重对照 6 种结构 × 3 个种子均通过。[二维复测](../C_image_fitting/README.md)另含 5×7 YAML 的 CPU、CUDA 验证。

[五模型脚本](verify_models.py)只读[参数表](../B_model_tests/param_table.csv)，核对每行模型的可训练参数量、官方自动宽度基准及三位小数比值。MLP 以 4 层匹配预算，其余主干为 1 层。该差异须随对照结果披露。训练沿用 `configs/smoke_frequency_{signal,image}.yaml` 的 128 点 1 Hz 正弦、8×12 合成 RGB、种子 42、Adam 和余弦调度。临时目录自动清理。无 CUDA 时跳过 GPU 并报告。仅在有意刷新[独立验收表](model_integration.csv)时给脚本加 `--record`，要求两种设备均通过。B 的 runs.csv 保留原样。

- 公共 prepare 和 fit 共 20 组通过，每组 5 次更新。检查中间特征、有限梯度、参数变化、配置、参数量、0/2/4/5 步日志、频段贡献和汇总。最高 Parseval 绝对误差约 1.78×10⁻¹⁵。
- best 和 last 共 40 份 checkpoint 加载到新实例并复算评价。末步预测与保存前逐元素一致。16 组带 RFF 的模型确认 B 不在优化器中，训练后不变，重载前清零再验证恢复。计数详见[公共接口](../../docs/interface_spec.md#参数量与冻结矩阵)。
- CSV 的 max_update 为训练前后参数最大绝对变化。仅 cafe_plus 行填写官方总量及三个误差字段。另取同设备同输入的全新模型，严格载入官方权重，以 MSE 反传并独立执行一次 Adam（学习率 0.001，无裁剪）。一维、二维在 CPU 和 CUDA 上各自比较，前向、可训练参数梯度、更新后参数的最大绝对差均为 0。未要求 CPU 与 CUDA 间逐位相等。
- 一维 MLP 在两种设备的最佳步均为 0，末步与最佳步分别保留。短程 smoke 结果只用于接口验证，正式模型预算、超参数和排名待评审。

## 第三阶段 · 公共数据模块

在仓库根目录使用 cafe_dsp，先运行单元测试，再运行[对照脚本](verify_datasets.py)。下列命令适用于 PowerShell，最后一行只在需要更新记录时使用。

```powershell
python -B -m unittest discover -s tests -v
python -I -B experiments/A_integration/verify_datasets.py
python -I -B experiments/A_integration/verify_datasets.py | Tee-Object -FilePath experiments/A_integration/datasets_verification.txt
```

本次 13 项单元测试通过，含 CUDA 对照，跳过 0 项。CPU 集成验证退出码为 0，[原始输出](datasets_verification.txt)包含 5 条 PASS。3×3 使用官方 utils.ImageFitting，3×4 与 4×3 复用下述提取方式读取全分辨率数据类的有序表。33 个点的坐标和 RGB 均与上游完全一致，恢复 CHW 逐元素一致。4×3 显式缩放到 3×3 与官方结果一致。另以 8 Hz、9 个点核验物理时间从 0.25 秒到 1.25 秒，间隔为 0.125 秒。

## 第二阶段 · 官方接口

蔡雨含负责公共训练框架、数据接口和集成。开发分支为 `feature/trainer`。

在仓库根目录使用已激活的 cafe_dsp，运行以下命令。解释器也可替换为本机该环境的完整路径。

```powershell
python -I -B experiments/A_integration/verify_official.py
```

[脚本](verify_official.py)要求干净且版本匹配的官方子模块。它在临时目录生成带位置标记的 RGB/RGBA PNG，固定 NumPy 和 torch 的测试种子为 0，不更新参数，不写入官方目录。常规 Demo、model 和 utils 直接导入。全分辨率 Demo 的可选依赖不齐，脚本通过 AST 仅提取并执行原文件的三个数据定义，详见[核验报告](../../docs/official_implementation_analysis.md)。

[本次标准输出](verification.txt)首行依次为上游提交、Python、NumPy、torch 和 torchvision 版本。PASS 表示断言通过，EXPECTED 是被验证的限制，SKIP 表示无可用 GPU。未预期异常或断言失败会导致非零退出码。若重新记录，请同时确认退出码和 CUDA 行，日志不属于正式实验结果。
