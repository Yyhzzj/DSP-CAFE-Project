# 双机 GPU 交接验收表 · v1

**当前结论为待实测。** 两列按 ZIP 的发送方向填写。预填的是任务约定，实测格暂留空。接收者记录下载、核验和重汇总结果。两人各在本地保留证据，由蔡雨含汇总后通过 GitHub 审查。运行中不修改跟踪文件，网盘只放获准的 ZIP。操作见[双机清单](../../docs/dual_gpu_handoff.md)。

| 项目 | 蔡雨含发 → 何宣仪收 | 何宣仪发 → 蔡雨含收 |
|---|---|---|
| 运行者 / job_id | cai / handoff_cai_v1 | he / handoff_he_v1 |
| 约定输入 | rect_5x7_synthetic，5×7，归一化 RGB | sine_1hz，128 点，128 Hz 采样 |
| 固定 git_commit | 62be14e5887244dd7aa7aa4630268cde07c2d272 | 62be14e5887244dd7aa7aa4630268cde07c2d272 |
| 发送机代号 / 操作系统 | | |
| GPU 型号 / 实际 device | | |
| Python / PyTorch / CUDA 构建 | | |
| 实际 actual_commit / git_clean | | |
| 子模块 cafe_commit | | |
| 预检时间 UTC / PLAN / 结果 | | |
| 实际 run_id / completed_steps / status | | |
| 实际 data_id / 生成参数（合成无文件哈希） | | |
| initial_state_sha256 实测 / 与本行任务预期一致 | | |
| best_step / best_mse / final_mse / final_psnr 或原因 | | |
| 发送方 ZIP 文件名 / 字节数 | | |
| 发送方 ZIP SHA256（64 位） | | |
| 上传 UTC / 受限文件链接 | | |
| 接收机代号 / 接收人 / 下载 UTC | | |
| 下载 ZIP SHA256（64 位） / 是否逐位一致 | | |
| 文件清点 / 身份 / 初始化 / 解压路径 | | |
| 接收方双行 CSV / 两个 run_id / 指标核对 | | |
| 异常、重试与证据位置 | | |
| 接收方结论 / 签字与日期 | 待验收 | 待验收 |

**通过要求**　两台不同的实体机均完成指定 CUDA 任务，各方向由对方通过 Drive 下载原包，收发散列相同。两台电脑分别汇总自己的本地尝试与对方下载的尝试，两份 CSV 的两个 run_id 集合相同，每个 run_id 的指标、版本和状态一致。任一步未完成就写“待验证”或“失败”并附原因。设备使用组内代号，避免用户名、主机序列号和个人绝对路径。

协调人最终结论、日期及复核记录：待验收。
