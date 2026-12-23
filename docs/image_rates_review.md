# PR #16 更新后的离线交付

PR #17 已合并为 33b8d8432c53c5f16da90abbd872573d2520ddfc。PR #16 仅取 4df8eb7044cea09fdb57f520b793cfd6cbd57c65 的配置树，文档第 7 节的半径和高频为空结论需修订。第 8 节把 LR=0.02 列为已确认，本次仍按提案看待。合并、授权和调度是三件独立的事。

## 只读预审

完整克隆后先 fetch PR #16 对应历史对象，初始化固定子模块。在根目录用 `python -B -m scripts.image_proposal results/draft16` 生成新目录。同名目录拒写。加 --verify 重建并逐字节校验，任何缺失、多余、改动均拒绝。只导出清单中的 126 个定义，忽略 5 个示例。提案保持原配置，原 YAML 未指定 eta_min，按公共默认仍为 0，不等于探针的 1e-5。必须待决策后重新生成、复核并单独固定执行版本。

proposal.csv 仅用于离线审批，所有状态 blocked，故意不符合公共调度入队格式。baseline 为已合并的公共代码参考点，proposal 为提案来源，不是最终执行 pin。镜像文件不入公共队列。每图、分辨率及种子生成独立 block，每块七项同机，按九块各 63 项分配。CAFE+ 三项共享 pair_group，MSE 基线仅一项。审批后必须签入准确的代码、配置、数据和审批清单摘要；正式门禁仍拒绝所有二维执行。

audit_attempts 在离线归一化记录上核验 runner、数据、初始化、配置、唯一成功、评价步序和重试集合。当前按提案的 6000/200 做契约测试。archive_verified 和 replay_verified 必须来自独立验包及重放过程，函数本身不执行重放。待接入实际二维 worker 后还需核验执行 HEAD、GPU 和环境、运行时初态、best/last 及 PNG。不得用任意布尔标记替代验收。详见 image_formal_design.md。

## 探针与复核

- 原结果 0bd7c5d；补测 cbee2c0（scripts.probe_rates）；续跑 bdc8742（scripts.continue_probe）。输入根分别为 results/q04、results/qnew。两个根的原始实验均保留在执行者本机，不在 Git 中。不得将续跑误计为额外独立种子。
- `python -B -m scripts.image_energy` 写新 results/energy.csv，已存在则拒绝覆盖。直接调用公共掩码，三图两尺寸含 DC 及去 DC 均用正交 FFT 检查 Parseval。原始图不再分发。
- 候选判据及证据见 experiments/A_integration/rates_v2。正式决策仍需明确统一 LR、是否保留论文敏感性对照、调度下限、边界、权重、mix、图像来源和拉伸方案等。
