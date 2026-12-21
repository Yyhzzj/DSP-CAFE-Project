# 双机 GPU 与 Google Drive 交接 · v1

目的为验证两台实体机能各自运行并能互收结果。只用下面两项 TinyMLP + MSE 合成 smoke，各 5 步。各自执行一次，不比较两项任务的模型效果。所有操作在本机仓库根目录的同一个 PowerShell 窗口逐段执行。每人只复制自己的角色块，再按 A 至 E 顺序执行。遇错即停。

## 蔡雨含清单

- [ ] **A** 在蔡雨含电脑核对 Git、cafe_dsp、CUDA、数据清单。检查 5×7 合成 RGB，35 个坐标。
- [ ] **B** 只预检并执行 `handoff_cai_v1`，记录 5 步 CUDA、两份权重及两张图片。等何宣仪本人也报告本机成功。
- [ ] **C** 打包本机结果，上传一个 ZIP，交付 run_id、受限链接和原始 SHA256。
- [ ] **D** 从 Drive 下载何宣仪的信号 ZIP，核对散列、解压并检查 7 个文件。
- [ ] **E** 本机重新汇总两条记录，和何宣仪逐行比对。汇总双方的[验收表](../experiments/A_integration/dual_gpu_handoff.md)。

```powershell
$runner = 'cai'
$job = 'handoff_cai_v1'
$dataId = 'rect_5x7_synthetic'
$peer = 'he'
$peerJob = 'handoff_he_v1'
```

## 何宣仪清单

**以下步骤全部由何宣仪本人在第二台实体电脑完成。** 不在蔡雨含电脑代跑 he。

- [ ] **A** 在第二台电脑核对 Git、cafe_dsp、CUDA、数据清单。检查 1 Hz 正弦、128 点、采样率 128 Hz。
- [ ] **B** 只预检并执行 `handoff_he_v1`，记录 5 步 CUDA、两份权重、频域字段及空 PSNR。等蔡雨含也报告本机成功。
- [ ] **C** 打包本机结果，上传一个 ZIP，交付 run_id、受限链接和原始 SHA256。
- [ ] **D** 用自己的账号从 Drive 下载蔡雨含的图像 ZIP，核对散列、解压并检查 9 个文件，含重建及残差图。
- [ ] **E** 在第二台电脑重新汇总两条记录，将本机环境、收发散列和双行汇总核对结果交给蔡雨含填写[验收表](../experiments/A_integration/dual_gpu_handoff.md)。

```powershell
$runner = 'he'
$job = 'handoff_he_v1'
$dataId = 'sine_1hz'
$peer = 'cai'
$peerJob = 'handoff_cai_v1'
```

## A　同步与环境检查

选择含这份清单的同一分支，审查期间用 `feature/dual-gpu-handoff`，合并后用 `main`。已有副本先检查 `git status -sb`，有本地改动时保留现场，使用独立干净副本。首次获取可在短路径的父目录运行以下命令，目标目录必须尚不存在。

```powershell
git clone --recurse-submodules --branch feature/dual-gpu-handoff https://github.com/Yyhzzj/DSP-CAFE-Project.git cafe-check
if ($LASTEXITCODE -ne 0) { throw '克隆失败，请检查路径、网络和 GitHub 访问权限' }
Set-Location cafe-check
```

已有副本在确认干净、已处于目标分支后执行 `git fetch origin`，再用 `git merge --ff-only origin/feature/dual-gpu-handoff` 更新。合并后将分支名改为 main。缺少子模块时在干净副本执行 `git submodule update --init --recursive`。若已有子模块本地改动，停下核查。

```powershell
$ErrorActionPreference = 'Stop'
$pin = '62be14e5887244dd7aa7aa4630268cde07c2d272'
git status -sb
$dirty = git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { throw '工作区检查失败或存在改动' }
git merge-base --is-ancestor $pin HEAD
if ($LASTEXITCODE -ne 0) { throw '缺少固定代码提交' }
$head = git rev-parse HEAD
$head
git -C third_party/CAFE rev-parse HEAD
conda env list
```

两人核对 `$head` 完全相同。固定提交是代码基线，含清单的实际 HEAD 会更晚；只检出固定提交看不到本轮新 ID。子模块必须为 `e4bfb3309f81f7400a6dc18f8e38d464867c9fba`。使用 `conda activate cafe_dsp` 或 `conda activate "本机已有环境的实际路径"`，确认 `python -c "import sys; print(sys.executable)"` 指向本人独立环境。不要在本轮安装或升级包。

```powershell
function Invoke-CafeCheck {
    & python -B @args
    if ($LASTEXITCODE -ne 0) { throw 'Python 检查或任务失败，停止本段' }
}
Invoke-CafeCheck -m pip check
Invoke-CafeCheck scripts/check_environment.py
Invoke-CafeCheck -c "import torch, torchvision, yaml; print(torch.ones(1, device='cuda').item(), torch.cuda.get_device_name(0))"
Invoke-CafeCheck scripts/check_project.py
Invoke-CafeCheck scripts/check_data.py --data-id $dataId
```

按[环境记录](environment.md)核对 Python、PyTorch 和 CUDA 构建。记录实际 GPU 与版本。CUDA 探针必须输出 1.0 和设备名。两份输入都由 train.smoke_data 本地生成，data_sha256 留空。清单校验与下一步预检共同核对生成参数，无需下载输入文件。

## B　每人仅执行指定任务

```powershell
Invoke-CafeCheck scripts/run_gpu_jobs.py --runner $runner --device cuda --job-id $job --dry-run
```

必须仅有一条符合本人的 PLAN，核对配置和 cuda。图像配置为 `configs/experiments/smoke_rect_5x7.yaml`，信号为 `configs/smoke_frequency_signal.yaml`。命令行 cuda 覆盖 YAML 默认设备。出现 SKIP、FAILED 或错误先看末节。不得省略 --job-id，否则还会调度历史 FFT 示例。

```powershell
Invoke-CafeCheck scripts/run_gpu_jobs.py --runner $runner --device cuda --job-id $job
```

确认 RUN 和 OK 对应本人的 ID，保留 OK 行的完整 result_path。下一段通过唯一成功尝试定位结果，不按目录时间猜测。

```powershell
function Read-CafeJson($path) {
    Get-Content -LiteralPath $path -Raw -Encoding UTF8 | ConvertFrom-Json
}
$ok = @(Get-ChildItem "results/gpu_jobs/$runner/$job/*/job.json" -File |
    Where-Object { (Read-CafeJson $_.FullName).status -eq 'completed' })
if ($ok.Count -ne 1) { throw '需要唯一成功记录，请核对 job.json' }
$attempt = $ok[0].Directory.FullName
$mine = Read-CafeJson $ok[0].FullName
$run = $mine.result_path
$rid = $mine.run_id
$receipt = Read-CafeJson "$attempt/receipt.json"
if ($receipt.run_id -ne $rid -or $receipt.initial_state_sha256 -ne $mine.initial_state_sha256) {
    throw 'receipt 与任务不一致'
}
$mine | Select-Object job_id, run_id, result_path, actual_commit, initial_state_sha256
```

以下检查函数用于本机和对方下载包。每个初始散列分别比对 GitHub 清单的对应行，两种模型输入维度不同，散列无需跨任务相等。

```powershell
function Confirm-CafeRun($root, $who, $id, $runId) {
    $spec = @(Import-Csv experiments/gpu_jobs.csv -Encoding UTF8 | Where-Object job_id -eq $id)
    $j = Read-CafeJson "$root/job.json"
    $dir = "$root/smoke/$runId"
    $s = Read-CafeJson "$dir/summary.json"
    $e = Read-CafeJson "$dir/environment.json"
    if ($spec.Count -ne 1 -or $j.runner -ne $who -or $j.job_id -ne $id -or
        $j.run_id -ne $runId -or $s.run_id -ne $runId -or $j.status -ne 'completed' -or
        $s.status -ne 'completed' -or $s.completed_steps -ne 5 -or $e.device -notlike 'cuda*' -or
        $spec[0].runner -ne $who -or $spec[0].git_commit -ne $pin -or
        $j.git_commit -ne $pin -or $j.actual_commit -ne $head -or $s.git_commit -ne $head -or
        $e.cafe_commit -ne 'e4bfb3309f81f7400a6dc18f8e38d464867c9fba' -or
        $e.git_commit -ne $head -or $s.git_clean -ne $true -or $j.data_id -ne $spec[0].data_id -or
        $s.data_id -ne $j.data_id -or $j.config_path -ne $spec[0].config_path -or
        $j.initial_state_sha256 -ne $spec[0].initial_state_sha256) { throw '运行身份、环境或结果不符' }
    $files = @('config.yaml','summary.json','environment.json','metrics.csv','best_model.pth','last_model.pth')
    if ($who -eq 'cai') { $files += @('reconstruction.png','residual.png') }
    foreach ($name in $files) {
        if ((Get-Item -LiteralPath "$dir/$name").Length -le 0) { throw "空文件 $name" }
    }
    if ($who -eq 'he' -and ($null -eq $s.final.frequency_mse -or
        $null -ne $s.final.psnr -or $s.final.psnr_reason -ne 'no_reference_peak')) {
        throw '信号评价字段不符'
    }
    $e | Select-Object gpu, device, python, torch, cuda_build, cafe_commit
    $s.final | Select-Object step, mse, psnr, psnr_reason, frequency_mse
}
Confirm-CafeRun $attempt $runner $job $rid
```

**双方在此互报本机成功，任一未通过就停在这里。** 记录每个 run_id、实测散列和实际 HEAD，暂不上传。

## C　打包与上传

对照 OK 路径、job.json 和本机输出再打包。默认生成 `results/packages/<job_id>__<run_id>.zip`，保持原名。

```powershell
Invoke-CafeCheck scripts/pack_result.py $run
$zip = "results/packages/$($job)__$rid.zip"
Get-Item -LiteralPath $zip | Select-Object Name, Length
Get-FileHash -Algorithm SHA256 -LiteralPath $zip
```

1. 工具输出与 Get-FileHash 必须一致，忽略十六进制大小写。检查压缩包，根目录为 job.json 和 smoke/<run_id>/，图像共 9 个文件，信号共 7 个。保留两份权重，勿夹带日志、隐私或额外目录。
2. 两人分别使用自己的账号进入[既有共享空间](https://drive.google.com/drive/folders/1ackLruyNRXrWDXoaGDUi7Hi2IgFVN_Q2)的 [05_Integration/gpu_workflow](https://drive.google.com/drive/folders/1t90yGd2_xfAUA5xhYLwblpyBnzFAEWPi)。只手动上传本人这个 ZIP，等待上传完成并刷新核对名称和大小。不上传根目录、任务表或解压副本，不新建同名目录，不改权限。
3. 每人通过私有 GitHub 交接记录提供任务 ID、run_id、实际 HEAD、ZIP 文件名、字节数、上传前 SHA256 和现有受限链接。对方从该记录独立取预期值。无访问权限时暂停并请负责人核对账号。不要开放公开链接。

## D　互换下载与核验

双方都要从 Drive 下载**对方**的单个原始 ZIP，勿整文件夹下载、重新压缩或使用本机历史包。先确认来源与文件名，按提示输入对方交付的信息。下载路径不加外围引号。校验失败禁止解压。使用短路径根目录；Windows 路径过长时可缩短外层接收目录名，保留包内完整 run_id。

```powershell
$peerRid = (Read-Host '对方提交的 run_id').Trim()
$expected = (Read-Host '对方上传前的 SHA256').Trim()
$download = (Read-Host '从 Drive 下载的 ZIP 完整路径').Trim()
if ($peerRid -notmatch '^[A-Za-z0-9_-]+$' -or $expected -notmatch '^[0-9a-fA-F]{64}$') {
    throw 'run_id 或 SHA256 格式错误'
}
$base = "$($peerJob)__$peerRid"
if ((Split-Path -Leaf $download) -cne "$base.zip") { throw '文件名与对方记录不符' }
$actual = (Get-FileHash -LiteralPath $download -Algorithm SHA256).Hash
$actual
if ($actual -ne $expected) { throw 'SHA256 不一致，禁止解压' }
$received = "results/received/$peer/$base"
if ((Join-Path $PWD "$received/smoke/$peerRid/reconstruction.png").Length -ge 240) {
    $received = "results/received/$peer/$($peerJob)__$($peerRid.Split('_')[-1])"
}
if (Test-Path -LiteralPath $received) { throw '接收目录已存在，禁止覆盖' }
Expand-Archive -LiteralPath $download -DestinationPath $received
$count = if ($peer -eq 'cai') { 9 } else { 7 }
if (@(Get-ChildItem -LiteralPath $received -Recurse -File).Count -ne $count) {
    throw '下载包文件数量不符'
}
Confirm-CafeRun $received $peer $peerJob $peerRid
```

核对接收目录中实际文件清单，不加载下载的 .pth。确认图像的两张 PNG 可打开，信号的末步 frequency_mse 有值、psnr 为空且原因为 no_reference_peak。将收到的散列、设备和实际下载时间填入对应方向。

## E　两台机器分别重汇总

仅传入本机本次成功的尝试目录与对方解压根目录，两者均直接包含 job.json。不要选整个历史结果树或仅选 smoke 子目录。

```powershell
$out = "results/handoff_$($runner)_$([guid]::NewGuid().ToString('N')).csv"
Invoke-CafeCheck scripts/collect_results.py --root $attempt --root $received --output $out
$rows = @(Import-Csv -LiteralPath $out -Encoding UTF8)
if ($rows.Count -ne 2) { throw '汇总必须恰有两行' }
foreach ($r in $rows) {
    if ($r.status -ne 'completed' -or $r.completed_steps -ne '5' -or $r.actual_commit -ne $head) {
        throw '汇总含失败、不完整或其他版本的记录'
    }
}
if (@($rows | Where-Object { $_.job_id -eq $job -and $_.run_id -eq $rid }).Count -ne 1 -or
    @($rows | Where-Object { $_.job_id -eq $peerJob -and $_.run_id -eq $peerRid }).Count -ne 1) {
    throw '双向任务映射不一致'
}
$rows | Sort-Object job_id | Format-List job_id, run_id, gpu, initial_state_sha256, best_step, best_mse, final_mse, final_psnr, final_psnr_reason, final_frequency_mse
$out
```

双方按同一 run_id 逐行核对，不按行号。两份 CSV 的 result_path 因存放位置不同可以不同。其余字段应一致，包括实际设备、版本、散列、最佳及末步指标。核实信号的空 PSNR 和图像未启用的频域字段保持空白。双向均确认后由蔡雨含填写最终结论。

## 异常处理（两人共用）

- 环境不符、设备不可用、代码或散列不一致时记录错误并停止。核对解释器、约定 HEAD、实际数据和配置。不得改用 CPU 冒充 GPU、移除散列或绕过 formal 限制。
- SKIP 先查本人的 job.json。completed 直接核对原结果，running 核查在运行进程和锁，禁止并发重跑。failed 保留尝试目录及 worker.log，修复原因后仅对原任务执行 `Invoke-CafeCheck scripts/run_gpu_jobs.py --runner $runner --device cuda --job-id $job --retry-failed`。如需更换配置、版本或分配，另登记新 ID。
- ZIP 已存在则复核原包。云端同名时先核对现有包的散列，一致就复用，不一致则暂停。下载损坏时保留异常记录，重新下载到新位置。不要用下载后的值替换发送方散列。
- 解压、汇总或身份检查失败时保留现场。核查目录层级、重复 run_id、包内容和交接记录。仅在确认来源与 SHA256 后使用空的新目录重试，禁止覆盖。若 PowerShell 窗口关闭，重新设置角色并执行 A，再读取 B 中的已有记录，勿重复训练或上传。
