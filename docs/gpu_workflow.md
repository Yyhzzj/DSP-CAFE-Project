# 双机 GPU 实验协作

**双机交接验收请直接使用[专用操作清单](dual_gpu_handoff.md)。** 当前清单同时保留六项 FFT 配对示例，省略 `--job-id` 会选择该运行者的全部可运行任务。交接只运行 `handoff_cai_v1` 和 `handoff_he_v1`，各自在对应的真实电脑上执行。

下文以 `kind: smoke` 为例。[pilot 预实验](pilot_v1.md)另用独立队列、pilot 子目录和 500 步上限。正式入口继续关闭，等待全组确认实验协议、数据和参数。下述命令在仓库根目录、已激活的 cafe_dsp 环境执行。公共脚本不安装依赖、不切换分支、不提交 Git、不访问 Google Drive。

## 1. 负责人准备数据和配置

实验负责人维护配置与任务分配。蔡雨含用 `cai`，何宣仪用 `he`。每项任务指定一人，每个配对组固定在同一位运行者的同一台电脑。两台机器各保留本地 results，不将正在写入的目录放入双向同步盘。

1. 从最新 main 的个人分支准备 [八段 YAML](../configs/README.md)。使用已注册的模型和损失。保留完整网格、评价时点、模型和数据字段。模版中的 TODO 不能用于训练。E5 数据使用[专用入口](../experiments/E_frequency_analysis/E5_REPLAY.md)。
2. 在 [data/manifest.csv](../data/manifest.csv) 登记唯一 data_id。所有 CSV 使用 UTF-8、英文逗号，首行字段保留，含逗号或双引号的字段使用标准 CSV 转义。路径统一用仓库相对路径和正斜杠，例如 `data/raw/example.png`。不写盘符、网络共享路径或 `..`。队列路径也识别 Windows 反斜杠。
3. 先提交代码和配置。用 `git rev-parse HEAD` 获取完整的 40 位小写提交号，再单独提交[任务清单](../experiments/gpu_jobs.csv)。通过 GitHub PR 审查，保持固定提交在运行分支的历史中。若采用 squash 导致固定提交不可达，须在合并后用实际合并提交重新登记并审查任务。已执行任务保留原记录，变更配置、版本或分配时使用新 ID。
4. 负责人确认分配并通知运行者。队列只放分配信息和经人工确认的归档信息。实时状态在本地 job.json。成员不在同一份 Git CSV 上轮流回写进度。

### 外部数据

两个运行者从有权访问的共享位置取得同一文件，放在相同相对路径。记录 path、size_bytes、sha256（64 位小写十六进制）、source（来源与版本）、license（许可和可共享范围）。generator、parameters 留空。YAML 的 data.data_path 与清单路径一致，任务 data_sha256 必须与清单、实际字节一致。下载后单独校验，禁止仅凭文件名认定一致。

```sh
python -c "from pathlib import Path; import hashlib; p=Path('data/raw/example.png'); print(p.stat().st_size,hashlib.file_digest(p.open('rb'),'sha256').hexdigest())"
python -B scripts/check_data.py
python -B scripts/check_data.py --data-id synthetic_rgb
```

第一条为路径示例，仅在本地有对应文件时执行。未传 data-id 时检查整个清单。任务执行时检查清单结构和本任务文件。文件缺失、大小/哈希不匹配、ID 重复都会失败。更换数据版本须更换 ID，原始文件不提交 Git。

合成数据留空 path、size_bytes、sha256 和任务 data_sha256。在 generator 与 JSON 格式的 parameters 中登记规则。sine_1hz 使用真实时间从 0 秒开始的 1 Hz 正弦，给出 n、sample_rate_hz。coordinate_rgb 按行生成 (y,x,y×x)，给出 grid_shape 和 normalize。脚本核对现有 train.smoke_data 支持的规则和参数，不执行 CSV 中的任意代码。

## 2. 填写 GPU 清单

| 字段 | 约定 |
|---|---|
| job_id | 全局唯一，忽略大小写检查重复。建议紧凑英文数字 ID，可含下划线或短横线，以字母或数字开头 |
| owner、runner | 负责人姓名或组内代号，运行者仅 cai 或 he |
| config_path、data_id、data_sha256 | 已提交的相对 YAML 路径、数据 ID 和外部文件散列 |
| git_commit | 固定代码提交，必须是当前 HEAD 或祖先。脚本核对该版本与 HEAD、工作树中的 Python 文件、依赖声明、官方子模块及本项 YAML，并拒绝未跟踪的 Python 源码。仅清单和文档更新可沿用固定版本 |
| pair_group | 独立任务留空。配对任务填写相同标识 |
| priority、status | 从 1 开始，越小越优先，同级按 CSV 行序。新任务填 pending。运行状态为 running、completed、failed。旧分配被新 ID 替代后标为 superseded，保留原版本与记录，不再调度或重试 |
| initial_state_sha256 | 可选，预期初始状态散列。留空时仍计算并记录实测值 |
| run_id、result_path、result_url | 公开交接任务中留空。运行信息保留在本机，受限链接只在小组聊天群私下交换 |
| elapsed_seconds、error_message | 分配时留空。本地按每次尝试记录耗时与错误 |

本轮 [CAFE+ 配对示例](../configs/experiments/fft/)仅用于 smoke。he 的一维组为 `smoke_fft_1d_v1`，cai 的矩形图像组为 `smoke_fft_2d_v1`。每组使用同一份初始模型散列，按 mse、uniform（fft）、weighted（fft_weighted）顺序执行。三份 YAML 只改变 loss。边界、权重、mix、步数及种子均为测试值。每组固定一种设备，跨设备复验需另建任务 ID 和组 ID。历史示例（含 v2）保留旧版本和 ID，标记 superseded。更换数据散列、配置或固定版本时使用新 ID。

## 3. 运行者同步和预检

先检查 `git status -sb`。如有个人开发改动，在独立克隆或单独 worktree 执行，保留原工作区。下面的更新命令用于干净且跟踪 main 的运行副本。评审期间可在对应 PR 分支单独预检。

```sh
git fetch origin
git pull --ff-only
git submodule update --init --recursive
git submodule status
conda activate cafe_dsp
python -B scripts/check_project.py
python -B scripts/check_data.py
python -B scripts/run_gpu_jobs.py --runner cai --device cpu --dry-run
python -B scripts/run_gpu_jobs.py --runner he --device cuda --dry-run
```

确认官方提交为 `e4bfb3309f81f7400a6dc18f8e38d464867c9fba`。dry-run 按任务和设备校验，仅显示计划、跳过、重复提示或错误，不建运行目录、不构造模型。预期初始状态在实际训练子进程中、第一次更新前核对。显式指定 CUDA 不可用时会失败。版本不符时人工核对 Git 历史与实际代码，不自动 checkout 或覆盖修改。

## 4. 执行和重试

两人分别在自己的电脑上运行对应命令。每个 runner 串行执行。用 `--job-id` 精确选一项，仍遵守分配与状态。支持 `--jobs`、`--manifest` 指向另存的清单。单跑示例和整批示例二选一。

```sh
python -B scripts/run_gpu_jobs.py --runner cai --device cuda
python -B scripts/run_gpu_jobs.py --runner he --device cuda
python -B scripts/run_gpu_jobs.py --runner cai --device cuda --job-id smoke_fft_2d_mse_v1
python -B scripts/run_gpu_jobs.py --runner he --device cuda --job-id smoke_fft_1d_weighted_v1 --retry-failed
```

- 正常路径为 pending → running → completed。任务预检或子进程失败则记 failed，继续处理其他可运行任务，整批返回非零。清单级错误如重复 ID、跨运行者的 pair_group 会在分配前直接拒绝。默认跳过已完成、运行中和失败的任务。`--retry-failed` 额外允许失败任务，不覆盖旧尝试。只想重试一条时同时传 job-id。
- 产物位于 `results/gpu_jobs/<runner>/<job_id>/<尝试ID>/`。job.json 是本次状态，request.json 是子进程输入，receipt.json 记录初始状态与 Trainer 实际返回的 run_id，worker.log 用于排错。训练文件在其下的 `smoke/<run_id>/`。训练前失败可没有 run_id。正常使用终端打印的 result_path，禁止按最近修改时间选择。
- 默认保留原配置的两份 checkpoint，二维另存最佳重建与残差。无逐步权重、批量中间特征或网盘上传。预留足够磁盘空间。Windows 建议短仓库路径和短 ID。
- 每个 runner 在本机有独占锁。硬断电后先确认父进程、子进程都已退出，核对 job.json、receipt.json、日志和 summary。人工备份并核实后才能清理对应遗留锁。未能确认完成的 running 尝试保留原状，以新任务 ID 补跑并注明旧 ID。不要删除旧记录来绕过跳过逻辑。
- 本地状态不会自动同步。更换电脑前先与原运行者交接并保留完整尝试目录。同一 runner 不应同时在两台机器启动。协调人定期核对共享汇总，必要时通过 PR 更新脱敏的任务状态。

## 5. 配对检查与 MSE 基线复用

同组固定代码、设备、数据及顺序、量程、模型结构、种子、训练与评价设置、保存开关。比较时忽略实验名和输出根目录，设备使用命令行实际指定值。pair_key 排除 loss 整段，config_key 包含损失及其参数。CAFE+ 的 MSE 与 FFT Loss 对照只允许损失和专属参数变化。公共校验仍拒绝未注册损失和 formal。

运行前（含 dry-run、跳过及重试）按 job_id 比对历史的 runner、config_path、git_commit、data_id、data_sha256 和 pair_group。相同 ID 的数据校验值发生变化即拒绝。合成数据沿用空散列。已完成记录的实测 initial_state_sha256 必须有效并符合当次 expected_initial_sha256 以及当前清单中所有适用的非空预期。不一致时停止并核查原始 job.json 和数据。失败尝试的错误预期不会阻止纠正后显式重试。

初始状态按 state_dict 的键排序，对名称、dtype、形状和连续 CPU 字节计算 SHA256，包含冻结 RFF 矩阵和持久 buffer。第一项成功后，本机同组后续任务必须匹配其初始状态。也可从已核验的基线 job.json 复制 initial_state_sha256 作为预期值。哈希不一致时在 fit 前停止，核对版本、设备、种子及初始化，不通过删除预期值规避真实差异。

重复任务 ID 会拒绝。不同 ID 的重复配置会提示，仍按分配执行。看到可复用提示后先在 dry-run 阶段核对成功的 MSE 结果、实际 GPU 和软件版本、pair_key、初始哈希、数据版本和评价步数。确认后由负责人在小组聊天群私下核对原 run_id、链接及校验值，在 PR 中仅引用原 job_id 调整未执行计划。需要独立重复时保留不同 ID。任何候选提示都不自动代表公平可比。

## 6. 汇总与手动共享

```sh
python -B scripts/collect_results.py
python -B scripts/pack_result.py "RESULT_PATH"
python -B scripts/collect_results.py --root results/received/cai --root results/received/he --output results/team_review_01.csv
```

1. 第一条默认从本地 results/gpu_jobs 收集，生成独立时间戳 CSV。每次尝试一行。completed 才填写性能，失败保留错误，未定义指标保留空白。elapsed_seconds 为整次尝试，elapsed_time 为 Trainer 累计训练与评价时间。正式比较前先筛选 status，再按任务检查是否为有效独立样本。旧的独立训练结果可指定 `--root results/smoke`，缺少的 job_id 不补造。保留原 CSV 列顺序，末尾追加 30 列。best_ 和 final_ 各含完整的 [18 项频域指标](../metrics/README.md)。按实际步号对照 metrics.csv 与 summary.json，旧记录缺失的字段及未定义值留空，真实数值 0 保留。
2. 将 RESULT_PATH 换成已完成任务打印的准确目录。打包在 results/packages 创建 `<job_id>__<run_id>.zip`，标准输出给出 SHA256。同名拒绝覆盖。包内含 job.json、config.yaml、metrics.csv、summary.json、environment.json 及配置启用的 best_model.pth、last_model.pth、reconstruction.png、residual.png。检查文件是否含私人路径和敏感信息。日志和输入数据不随包共享。
3. **唯一云端位置为小组共享空间 `DSP-CAFE-Shared`**，受限链接从小组聊天群获取。按下表手动上传 ZIP 至对应的既有目录，无需 runner/job_id 子目录。上传前检查 job_id、run_id 与 ZIP 的 SHA256，重复内容直接引用，同名不同内容暂停核实。不要上传本地根目录或已打包的解压副本。CAFE+ MSE 同条件基线只保留一份，其他实验通过原 job_id、run_id、pair_group 引用。

   | 用途 | 云端归属 |
   |---|---|
   | 授权图像、信号原件 | 01_Data/images、01_Data/signals |
   | 图像拟合、FFT 优化、频率分析预实验 | 02_Image_Fitting/pilot、03_FFT_Optimization/pilot、04_Frequency_Analysis/pilot |
   | 公共框架、模型、损失接口、GPU 工作流验收 | 05_Integration 下的 framework、models、fft_loss、gpu_workflow |
   | 正式实验 | 正式入口获批后按主题进入对应 formal，目前不使用 |
   | 历史归档 | 06_Archive，先由负责人确认 |

   **GitHub 是任务、代码、配置与版本的唯一来源。** 仓库公开，run_id、包校验值、受限链接及交接记录仅在小组聊天群私下交换。公开材料须先脱敏。云端不维护第二份任务清单。运行状态保留在本机。上传和下载均为手动操作，不修改权限。若使用本机暂存目录，可给 pack_result.py 追加 `--output-dir "本机暂存根目录/05_Integration/gpu_workflow"`。只替换为个人本机路径，不写入团队配置。

4. 接收者下载到 results/received，在 PowerShell 用 `Get-FileHash -Algorithm SHA256 文件名.zip` 或 Linux 用 `sha256sum 文件名.zip` 对照登记值。仅解压可信且匹配的包，每份单独解压到 `results/received/<runner>/<job_id>__<run_id>/`，保留 job.json 和 smoke 的相对位置。由协调人执行第三条命令。多个 root 必须互不重叠，重复 run_id、汇总与日志不一致或输出文件已存在均应先排查。两人只交换产物，不互相修改本机队列状态。

验收记录见 [A 组 GPU 协作复测](../experiments/A_integration/README.md)。

Windows 路径过长时，双机清单会将本地外层接收目录缩短为 `<job_id>__<run_id 的末段>`。ZIP 文件名和包内目录保留完整 run_id，遇到目标重名即停止。汇总仍以 job.json 中的完整标识为准。
