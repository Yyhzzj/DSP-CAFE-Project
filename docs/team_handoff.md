# 公共框架交接 · 待全组评审

目前只有 smoke 已验证，正式参数待全组确认。已合并的公共框架与频域模块以 main 为基线。五模型已注册，PR #5 的二维验证已纳入[集成验收](../experiments/A_integration/README.md)。PR #6 已完成模型验收。

## GPU 任务交接

项目沿用下列五人分工。蔡雨含（cai）和何宣仪（he）额外承接 GPU 运行。负责人通过 PR 提交配置、外部数据来源和许可、校验值及[分配清单](../experiments/gpu_jobs.csv)。同组配对交给同一人。两位运行者先按[GPU 协作指南](gpu_workflow.md)核验版本与数据，分别在本机预检、执行和汇总。协调人在小组聊天群私下核对 run_id、初始化散列、失败记录、受限网盘链接及包校验值。公开仓库仅保留空白交接表。共享清单不承载实时写入，禁止自动提交结果。

## 差异与处理

| 交接前 | 本轮规则 | 仍需完成 |
|---|---|---|
| 规划模板与运行 YAML 字段不同，输出和参考峰值散落 | 八段配置，output.root 与 evaluation.reference_peak 各有唯一来源 | 正式参数、数据 ID、预算与 formal 验证 |
| 入口分支直接选择模型和 MSE | build_model、build_loss，未注册项报错 | 正式模型预算、频段权重与 mix |
| 基础评价位于训练循环文件 | metrics.evaluate 按需返回 18 个频域字段，loss 独立 | 正式边界及探索脚本迁移 |
| 日志、汇总命名和 run_id 不统一 | metrics.csv、summary.json，标识含数据 ID 和唯一后缀 | 历史目录原样保留 |
| 无图像输出 | 最佳模型重建、逐通道绝对误差，裁剪只用于显示 | 正式对照图与分析 |
| 仅在已有环境运行 | 从 YAML 独立重建验证，见[环境记录](environment.md) | 其他成员设备实测 |

## 首次获取和分支

获得权限后在支持 Conda 的终端运行。先用 conda env list 确认没有需要保留的同名环境；已有环境按[环境说明](environment.md)核验。

```sh
git clone --recurse-submodules https://github.com/Yyhzzj/DSP-CAFE-Project.git
cd DSP-CAFE-Project
git fetch origin
git branch -a
git switch -c feature/models --no-track origin/main
git submodule update --init --recursive
git submodule status
conda env create -f environment.yml
conda activate cafe_dsp
python -m pip check
python scripts/check_environment.py
```

上例仅用于新建B分支，其他成员替换个人分支名。已有本地分支直接 git switch 到对应分支，已有远程分支用 `git switch --track origin/分支名`。不得重置他人工作。本轮协作工具在 feature/gpu-workflow 上评审。核对子模块提交 `e4bfb3309f81f7400a6dc18f8e38d464867c9fba`，不要编辑 third_party/CAFE。

## 谁从哪里开始

全员先读[接口](interface_spec.md)、[实验协议](experiment_protocol.md)、[运行与重载](training_smoke.md)和[贡献规范](../CONTRIBUTING.md)。以下每人均需执行下一节的公共检查，然后执行各自补充测试。跨目录改动先开 Issue 协调，不替其他成员修改实现。

### 蔡雨含 · feature/trainer

负责公共训练框架、数据接口、配置、日志、GitHub 管理、集成测试与协调。阅读[源码核验](official_implementation_analysis.md)和[结果格式](../results/README.md)。维护 datasets.py、train.py、trainer.py、training_config.py、configs/、experiments/A_integration/ 及公共测试。已有全网格、调度和异常记录；接收各模块 PR 后核对输入布局、注册校验与输出字段。等待各负责人交付与全组定稿，不代写各算法。保留两种旧模型回归，另按[测试清单](../tests/README.md)执行五模型训练、重载和二维验证。

### B · feature/models

负责 MLP、RFF、RFF+Chebyshev、CAFE、CAFE+ 与模型测试。五模型已进入 main，见[模型入口](../models/README.md)与[参数预算](../experiments/B_model_tests/param_table.csv)。工厂与 YAML 共享校验。跨模型按可训练参数量比较，单列总量及冻结 B。MLP 深度 4，其余主干深度 1，正式对照是否采用该方案待确认。保留 B 的原始 runs.csv，公共验收另存[独立记录](../experiments/A_integration/model_integration.csv)。

### 王添悦 · exp/image-fitting

负责二维图像拟合、论文复现、模型对照与消融实验。PR #5 已合并，矩形量程、最佳模型重建及配对条件见[二维验证](../experiments/C_image_fitting/README.md)。在 experiments/C_image_fitting/、configs/experiments/ 工作，使用公共 train.py、模型和指标。正式对照等待[图片授权与 ID](../data/README.md)、预算及配对设置确认。

### 郭旭娇 · feature/fft-loss

负责 FFT Loss、无权 FFT 与 MSE 等价性验证和频率加权优化。阅读[损失接入](../losses/README.md)与接口的损失章节。在 losses/、experiments/D_fft_optimization/ 和对应测试开发。已有 loss_inputs 统一适配，两输入均保留梯度，禁止在损失内重复 reshape。等待权重和组合策略评审，不改模型或频段评价。PR #4 的均匀与加权实现已接入公共配置。通过[配对 smoke](../configs/experiments/fft/)核对同一初始状态下的梯度、日志及重载。涉及正式实验的变更另行评审。

### 何宣仪 · feature/frequency-metrics

负责一维频率机制实验、频谱分析及频段评价指标。阅读[评价入口](../metrics/README.md)和接口中 time_s、参考峰值约定。在 metrics/、experiments/E_frequency_analysis/ 和对应测试开发。复用 make_1d_coordinates 与 evaluate，使用实际 Hz，公共 Trainer 已传入采样率、网格及量程。通过 feature_names() 查询当前模型支持的层，正式频段参数仍待评审，不改损失、模型或训练循环。补测已知频率信号、采样间隔、无参考峰值及零误差边界。

## 启用与迁移频域评价

各组员可复制[一维](../configs/smoke_frequency_signal.yaml)或[二维](../configs/smoke_frequency_image.yaml)配置，经 train.py 运行。只需在 evaluation 下配置 frequency，不单独创建评价子类。旧配置缺省或设置为 null 时保持原行为。指标含义见[评价说明](../metrics/README.md)。

**后续待协调**　蔡雨含与何宣仪共同确认 E5/E6 的数据重放、历史产物兼容及迁移时间，再将临时 FrequencyTrainer 替换为公共 Trainer。先按 [E5 重放说明](../experiments/E_frequency_analysis/E5_REPLAY.md) 核对坐标及目标，再对齐相同权重的各频段指标、日志与 checkpoint。迁移前保留现有实验入口和专用配置，避免同一次评价重复计算 FFT。公共 smoke 的 1 Hz 正弦与合成 RGB 不用于替代 E5 数据。

## 首次提交与 PR

在根目录运行以下检查。无 CUDA 时记录跳过原因，不能写成通过。

```sh
python scripts/check_project.py
python -B -m unittest discover -s tests -v
python -B train.py --config configs/smoke_tiny.yaml --device cpu
python -B train.py --config configs/smoke_cafe.yaml --device cpu
python -B train.py --config configs/smoke_tiny.yaml --device cuda
python -B train.py --config configs/smoke_cafe.yaml --device cuda
```

下例按实际修改替换文件与分支。不要提交结果目录、训练权重、私有路径或授权信息。

```sh
git status -sb
git diff --check
git add -- models/README.md
git diff --cached --check
git diff --cached
git commit -m "docs: clarify model registration"
git push -u origin feature/models
```

在 GitHub 的 Pull requests → New pull request 选择个人分支。以 main 为目标并复核差异。关联 Issue，说明接口变化、实际命令、通过与跳过项、未决依赖，交由相关成员审查。未经确认不合并。正式开放条件见[配置说明](../configs/README.md)。
