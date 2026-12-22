# 一维正式实验审核与交班 · 准备阶段历史快照

> 以下记录对应准备分支。当前批准范围、固定版本与执行方式以[一维交付手册](formal_1d_run.md)为准。

仅审核一维，二维和 FFT 对照不在本清单内。负责人终审取代额外成员回复。当前不允许正式训练，未提交 GPU 执行。PR #12 已合并为 60b2c7ad221e1816dcd39b01ba16a75f2954b7ff，准备工作在独立分支。

## 1　后处理接口

对照 [F5.0](../experiments/E_frequency_analysis/FORMAL_1D_ANALYSIS_PROTOCOL.md) 与 [后处理说明](../experiments/E_frequency_analysis/POSTPROCESS_1D.md)。原模块由何宣仪维护。

- analysis_core.py 对真实目标和预测采用双精度、正交完整谱，以实际目标均方归一化。实际目标的正负频点与余集分开统计，DC/Nyquist 留在余集。单边幅值为 2|X|/√N，正弦相位为 arg(jX)，相差环绕，过小幅值标无效，复系数误差独立保留。
- replay_1d.py 以 weights_only 读取已核实来源的 best/last，核对配置、种子、步数和三处记录的 MSE、frequency_mse。strict=True 恢复包括 B 的完整状态，复用公共目标入口和模型构造，eval/inference_mode 全网格重算。analyze_1d_results.py 另审计身份、数值误差及两份 checkpoint 配对。重放比较依 math.isclose，分析阈值与例子仍需单独签核。
- summarize_1d_results.py 区分 checkpoint 和数据，拒绝重复种子、无效配对及阶段混用，保留缺失和未定义项，样本标准差 n−1，单个样本不报 SD。必须先按指定清单核验包 SHA、任务、初始化、MSE 损失、训练超参数及所有评价点。独立分析器不检查所有这些约束，不得混入其他损失的记录。
- PR 新增 31 项测试，14 项数值、7 项集成、10 项统计。合并前预览树与实际 main 文件树一致。198 项中 197 通过，因缺少可选 matplotlib 跳过三种子绘图；未测行覆盖率。准备分支加两项门禁回归后 200 项中 199 通过、同一项跳过。额外在临时目录用低频 MLP、混合 CAFE+ 各单步 pilot 在 CPU/CUDA 重放 best/last，8/8 通过。未用该测试替代真实 500 步产物验收。

## 2　参数预算公平性

[论文 §4.2 表 4](https://openaccess.thecvf.com/content/CVPR2026/papers/Ke_Content-Aware_Frequency_Encoding_for_Implicit_Neural_Representations_with_Fourier-Chebyshev_Features_CVPR_2026_paper.pdf#page=7) 的二维编码组合消融是结构依据。此处是自定义一维等预算扩展，不能称作论文同任务、精确等参或等算力复现。对照 [官方 model.py](../third_party/CAFE/model.py)、[参数表](../experiments/B_model_tests/param_table.csv)、models 下的 mlp、rff、chebyshev、cafe 与十份原始 pilot 配置。未按表现调参。

| 注册名 | 编码宽度 | 隐藏宽度 | 主干隐藏层 | 乘积支数 | 可训练及总 Parameter | 冻结 B 元素 |
|---|---:|---:|---:|---:|---:|---:|
| mlp | 1 | 238 | 4 | 无 | 171361 | 0 |
| rff | 176 | 334 | 1 | 无 | 171343 | 88 |
| rff_chebyshev | 206 | 322 | 1 | 无 | 170983 | 88 |
| cafe | 176 | 226 | 1 | 3 | 171535 | 88 |
| cafe_plus | 206 | 206 | 1 | 3 | 170775 | 88 |

四种编码模型使用 88×1 高斯 B，尺度 30，sin/cos(2πBx) 共 176 通道。同一种子的 B 实测相同。官方 B 为冻结 Parameter，项目 B 为持久 buffer，纳入散列和 checkpoint，五模型冻结 Parameter 均为 0。cheb_order=30 与官方一样包含 T0 至 T29。两种 RFF 基线有 Linear+ReLU 投影；两个 CAFE 版本先做三支独立仿射逐元素乘积。随后各有一层 Linear+ReLU 主干和线性输出。纯坐标 MLP 为四层 ReLU 隐藏层。

编码模型参数数目为 m(d+1)h+(h+1)h+h+1，m=1 或 3。MLP 为 2h+3(h+1)h+h+1。最大偏差相对 CAFE+ 为 760/170775，约 0.445%。参数匹配可接受，深度、宽度、非线性和计算路径不同，不能把差异完全归因于单一算子。RFF 尺度针对模型坐标，不是以 Hz 表示的物理频率。

## 3　任务与预检

[30 行任务](../experiments/formal_1d_v1.csv)全部由 he 执行。[配置](../configs/formal_1d_v1)由对应 pilot 仅更改阶段、实验名、seed、更新数。两种原始信号、1024 点、1024 Hz、五模型，42/43/44，完整网格 MSE，Adam 固定 0.001，6000 次更新，步 0 到 6000 每 100 步评价，共 61 点。沿用无调度、无衰减、无裁剪，10/25 Hz、相对能量阈值 1e-12，无参考峰值。最佳按日志最小 MSE，末步主报。合成信号无文件哈希。

在包含本清单的准备分支根目录，激活 cafe_dsp 和子模块后仅运行

~~~powershell
git status -sb
git submodule status
python -B scripts/check_project.py
python -B scripts/check_data.py
python -B -m scripts.plan_1d --dry-run
~~~

检查 30 条 PLAN、全部 he cuda，零训练调用。专用预检读取已校验的 pilot 模板，逐项验证正式 YAML、固定代码、数据、参数表、GPU 初始化和哈希。它没有训练分支。pending 是分配状态，不代表批准。普通训练和批量入口仍拒绝 formal。

## 4　环境和批准门槛

预检输出 PREFLIGHT 环境记录，由何端保留原始输出。当前沿用 seed_everything，设置 Python、NumPy、Torch 种子，cuDNN deterministic=true、benchmark=false。没有强制全局确定性或更改 TF32。须对照驱动、CUDA、cuDNN、TF32 matmul/cuDNN、matmul precision、autocast、确定性算法、warn_only、CUBLAS_WORKSPACE_CONFIG、显存总量。两机不能默认环境一致。

批准后须在仅限该一维矩阵的执行版把环境快照随每次运行写入 environment.json，延续 CUDA fit 开始重置峰值、末尾读取 allocated 和 reserved 字节（分开列，含在用张量）。elapsed_time 同步计时更新和评价，wall_time 包括循环写盘，elapsed_seconds 包括预检与进程开销。正式执行、汇总、打包需同步支持受限一维路径，保留其他正式拒绝测试。新代码须重新固定提交、更新批准版清单、重做批量 dry-run，禁止手改 kind。

以下为未来执行版命令模板，当前不可执行。只有收到蔡雨含批准和可运行版本后，何宣仪本人核对新版本及 30 条 PLAN，再执行最后一行。

~~~powershell
python -B scripts/run_gpu_jobs.py --runner he --device cuda --jobs experiments/formal_1d_v1.csv --dry-run
python -B scripts/run_gpu_jobs.py --runner he --device cuda --jobs experiments/formal_1d_v1.csv
~~~
