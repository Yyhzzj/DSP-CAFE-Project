# 二维交接 · 仅预检

运行代码固定点 68b17b998e1c929ab2f3df4320dad8fa49c65ef3。它不含后续队列，必须完整检出交付通知中的清单提交。当前 image_release.json 的 approved=false；未获负责人批准前只允许 dry-run。不要自行改锁。审批后另行提交准入变更并重跑预检。

使用全新短路径，Git 完整历史，子模块递归初始化，工作区保持干净。蔡雨含选择 cai，何宣仪选择 he。各 63 项，蔡 5 个 512 区组和 4 个 256 区组，何相反。蔡的 512 是 04 全部种子及 0891 的 42、43；其余 512 归何，256 的分配相反。每个区组七项不拆机。

~~~powershell
conda activate cafe_dsp
git submodule update --init --recursive
git status -sb
python -B -m pip check
python -B scripts/check_environment.py
python -B scripts/check_data.py --manifest data/formal_images.csv
$who = 'cai'  # 何宣仪改为 he
$q = "experiments/formal_2d_$who.csv"
$opts = @('--runner',$who,'--device','cuda','--jobs',$q,'--manifest','data/formal_images.csv')
python -B scripts/run_gpu_jobs.py @opts --dry-run
~~~

新副本须见 63 PLAN，无 FAIL。每人回传版本、PREFLIGHT、数量。预检核对两个完整队列、标签、原图、配置、固定代码及子模块，CPU 重建初态含持久 buffer。运行时重新核对实际 CUDA 数据、FP32、初态、损失、调度及优化器。runner 为分配标识，不提供账号认证。每机单进程，历史结果与锁不得手删。

## 未来批准后的操作

仅在收到另行发布的已批准执行提交并完成以上检查后，才可移除 --dry-run。失败保留 job.json 和 worker.log，按原 ID 重试，先带 --job-id 和 --retry-failed 预检，确认只一条 PLAN 再执行。失败从头重跑；完成项跳过。running 或锁残留先联系负责人。

~~~powershell
python -B scripts/run_gpu_jobs.py @opts
# 只有失败时
$id = Read-Host 'failed job_id'
python -B scripts/run_gpu_jobs.py @opts --job-id $id --retry-failed --dry-run
python -B scripts/run_gpu_jobs.py @opts --job-id $id --retry-failed
# 全部完成后
python -B -m scripts.archive_2d --runner $who --output "results/formal_2d_$who.csv"
~~~

归档只接受每任务唯一成功记录。保存 VERIFIED 大小及 SHA256，保留本地原目录。results/packages 下每包十项，包含 job.json、快照、环境、曲线、摘要、最佳/最终权重、两张最佳预测图和 band_energy.csv。相同 ZIP 复核后复用，CSV 拒绝覆盖。MSE 存 02_Image_Fitting/formal，两个扩展存 03_FFT_Optimization/formal，以 job_id 引用相同 MSE。接收方先逐包验哈希，再独立解压，禁止将不同 attempt 的 job.json 覆盖。汇总与配对规则见 experiments/C_image_fitting/FORMAL_2D_PLAN.md。共享链接与校验记录私下交换。
