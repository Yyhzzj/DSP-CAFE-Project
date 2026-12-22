# 一维正式训练 v1 · 何宣仪交接

仅限收到蔡雨含启动通知后的 he 独立 CUDA 副本。全量克隆仓库含历史、递归初始化子模块，使用短路径。检出交付通知中的完整执行提交，勿直接检出清单内的代码 pin。运行时清单和 YAML 均以 GitHub 为准。

- 代码 pin 8ff7c74437f217971150b80c2c8b0cfab52ebc36，后续清单提交不改变运行代码。脚本会读取审批版本 19c865a 的 YAML 逐一核对，勿使用浅克隆。子模块 e4bfb3309f81f7400a6dc18f8e38d464867c9fba。
- [唯一执行清单](../experiments/formal_1d_v1.csv)，仅 he、CUDA、指定 30 项。低频和混合信号各 5 个模型 × 3 个种子 42/43/44。N=1024，采样率 1024 Hz，频段 10/25 Hz。FP32 无 AMP，Adam 固定 0.001，MSE，全网格 6000 次更新，无调度、无裁剪、无衰减。每 100 步含初始点，共 61 个评价点。最佳按最小 MSE，末步主报，不保证 6000 步已收敛。
- 普通 train.py、任意自建队列及二维正式实验仍被拒绝。此为配置和流程校验，runner 是任务分配标记，不提供账号身份认证。

## 在同一 PowerShell 窗口执行，任一步失败就停止

~~~powershell
conda activate cafe_dsp
git status -sb
git submodule status
python -B -m pip check
python -B scripts/check_environment.py
python -B scripts/check_project.py
python -B scripts/check_data.py
$q = 'experiments/formal_1d_v1.csv'
python -B scripts/run_gpu_jobs.py --runner he --device cuda --jobs $q --dry-run
~~~

新副本应有 30 条 PLAN 和一份 PREFLIGHT。禁止在仓库根写未忽略的日志。检查 30 条 config_key、初始化核对通过、环境符合预期后再等待启动通知。不要并发打开第二个调度进程。

## 仅在收到启动指令后

~~~powershell
python -B scripts/run_gpu_jobs.py --runner he --device cuda --jobs $q
~~~

正常退出仍须核查 30 项均成功。已完成任务自动跳过。若为 failed，保留 job.json 和 worker.log，修复后只重试原 ID，重试从头开始。若 running 或锁残留，先确认没有进程并请负责人核对现场。不要删除记录或盲目重启。

~~~powershell
$id = Read-Host '失败的 job_id'
python -B scripts/run_gpu_jobs.py --runner he --device cuda --jobs $q --job-id $id --retry-failed --dry-run
# 仅确认出现该项 PLAN 后
python -B scripts/run_gpu_jobs.py --runner he --device cuda --jobs $q --job-id $id --retry-failed
~~~

## 完成后汇总、打包与分析

~~~powershell
python -B -m scripts.archive_1d --pack --output results/formal_1d_v1.csv
~~~

只收集本清单每项唯一成功记录，检查 61 个评价点，复用公共汇总器及 pack_result，逐文件验证现有或新建的 30 个 ZIP。同名 CSV 不覆盖，必要时指定新文件名。保留命令输出中的 VERIFIED、字节数、SHA256，手动上传 results/packages 中对应原包至 04_Frequency_Analysis/formal。接收方逐包核验，保持 job.json 与 formal/<run_id>/，重汇总时对每个解压根单独传 --root。仅在组内私下交换运行记录与链接。

按[后处理说明](../experiments/E_frequency_analysis/POSTPROCESS_1D.md)用本机成功汇总作为 --summary，重放 best/last，确认审计与配对通过，再以 --kind formal --seeds 42 43 44 汇总。分析阈值另行确认，禁止把示例阈值当作正式决定。

## 环境与开销

不强制更改 TF32 或全局确定性算法。保留原始 seed_everything 及 cuDNN deterministic=true、benchmark=false。每次将驱动、GPU、CUDA、cuDNN、运行时 dtype、AMP、TF32 双开关、matmul 精度、全局确定性和随机种子等记录到 environment.json。记录实际状态，不保证跨设备逐位一致。

summary.json 的 elapsed_time 是分段同步的训练及评价累计时间，wall_time 含循环内主要写盘；job.json 的 elapsed_seconds 含单项预检、启动和退出，不含整批前置审核。fit 开始重置 CUDA 峰值，含已驻留模型和数据。allocated 和 reserved 各自按字节记录，除 2^20 得 MiB，勿相加。
