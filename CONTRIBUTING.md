# GitHub 协作规范

main 是稳定分支，禁止未经检查直接修改或推送。每人使用自己的分支，按 Issue 说明目标、依赖和验收标准。

成员 | 职责 | 开发分支 | experiments/ 子目录
---|---|---|---
蔡雨含 | 公共训练框架、数据接口、项目集成 | feature/trainer | A_integration
曾洢娜 | 五种模型实现及官方一致性核验 | feature/models | B_model_tests
王添悦 | 二维图像拟合与论文复现 | exp/image-fitting | C_image_fitting
郭旭娇 | FFT Loss 与频域优化 | feature/fft-loss | D_fft_optimization
何宣仪 | 一维频率实验、频谱分析和评价指标 | feature/frequency-metrics | E_frequency_analysis

## 开始工作

首次克隆、环境和各成员接入方法见[团队交接](docs/team_handoff.md)。交接 PR 尚未合并时，以下新建分支命令的起点请改用 origin/feature/trainer，避免拿到旧 main。分支若已存在，先核对历史与上游跟踪关系。

下例以蔡雨含的分支为例，其他成员替换分支名。

```sh
git status
git fetch origin
git switch main
git pull --ff-only origin main
git switch -c feature/trainer
git submodule update --init --recursive
```

已有本地分支用 `git switch feature/trainer`，仅远程存在时用 `git switch --track origin/feature/trainer`。切换前保存本地工作。修改公共接口前必须先更新 docs/interface_spec.md，告知上下游负责人并确认影响。禁止直接编辑官方代码。

## 提交和审查

保持单次提交目的明确，使用 docs、feat、fix、test 等前缀说明改动。只暂存本次相关文件。示例适用于文档更新。

```sh
git diff
python scripts/check_project.py
python -B -m unittest discover -s tests -v
python -B train.py --config configs/smoke_tiny.yaml --device cpu
git add docs/interface_spec.md
git diff --cached --check
git diff --cached
git commit -m "docs: clarify proposed tensor shapes"
git push -u origin feature/trainer
```

提交前核查 staged diff、子模块指针和输出目录，禁止提交凭据、绝对私人路径、大数据或临时权重。请在 PR 标明配置键、张量布局、量程和结果字段的兼容性变化。公共接口尚待全组 review。

向 main 发起 Pull Request，关联 Issue，写明运行方式、实际测试结果和未测试项。请相关成员复查代码、接口兼容性、数据与敏感信息。完成基础检查和受影响模块测试后再合并，未通过时说明原因并修复。

## 同步及冲突

在个人分支且工作区干净时运行 `git fetch origin` 和 `git merge origin/main`。若冲突，用 `git status` 定位，和原作者逐段核对后编辑，禁止直接覆盖他人代码或强推。用 `git add <已解决文件>` 标记，复测后执行 `git merge --continue`。无法判断时用 `git merge --abort` 退出并协商。子模块指针冲突需核实提交与版本文档。
