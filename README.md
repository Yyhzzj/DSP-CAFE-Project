# DSP-CAFE-Project

[一维正式队列与归档指南](docs/formal_1d_run.md) · 仅授权指定的 he CUDA 队列，二维正式入口仍关闭。历史 smoke 和 pilot 使用原来的版本。

五人协作复现《Content-Aware Frequency Encoding for Implicit Neural Representations with Fourier-Chebyshev Features》，研究引入 FFT 频域损失后，图像拟合质量和各频段误差如何变化。已完成源码核验、公共数据模块、训练循环与基础评价的小规模验证。

**团队入口**　先读[交接清单](docs/team_handoff.md)、[接口规范](docs/interface_spec.md)和[实验协议](docs/experiment_protocol.md)。当前分支开放 smoke 验证和[有限的一维与二维 pilot](docs/pilot_v1.md)，正式接口待五人评审。

## 双机 GPU 协作

首次跨机交接请按[蔡雨含与何宣仪的独立清单](docs/dual_gpu_handoff.md)各执行一项。只运行自己的 `handoff_*` 任务，命令必须带 `--job-id`。下方通用预检会列出其他任务。

负责人提交 YAML、[数据清单](data/manifest.csv)和[任务分配](experiments/gpu_jobs.csv)。蔡雨含使用 `cai`，何宣仪使用 `he`。运行者先执行 `python -B scripts/run_gpu_jobs.py --runner cai --device cpu --dry-run`，按分工替换 runner。当前示例仅用于 smoke。任务状态与产物保存在本地 results，打包后手动通过 Google Drive 共享。详见[操作与重试说明](docs/gpu_workflow.md)。

## 研究目标与技术路线

1. 固定[官方 CAFE](https://github.com/JunboKe0619/CAFE) 版本，核对数据预处理、坐标和模型行为。
2. 用小样本检查坐标与像素对应关系，打通公共训练流程，复现二维基线。
3. 通过一维信号核验频谱指标。固定数据、初始化和训练预算后，对照基线评估 FFT Loss。

## 五人分工

成员 | 职责 | 开发分支 | experiments/ 子目录
---|---|---|---
蔡雨含 | 公共训练框架、数据接口、项目集成 | feature/trainer | A_integration
B | 五种模型实现及官方一致性核验 | feature/models | B_model_tests
王添悦 | 二维图像拟合与论文复现 | exp/image-fitting | C_image_fitting
郭旭娇 | FFT Loss 与频域优化 | feature/fft-loss | D_fft_optimization
何宣仪 | 一维频率实验、频谱分析和评价指标 | feature/frequency-metrics | E_frequency_analysis

## 项目目录

- third_party/CAFE/ 存放官方子模块，版本和许可见[核验记录](docs/official_code_version.md)。
- configs/ 存放配置模板和 experiments/ 下的实验配置。data/ 存放本地数据。
- [datasets.py](datasets.py) 提供图像读取、坐标生成和布局转换。[train.py](train.py) 为测试入口，[trainer.py](trainer.py) 提供训练循环和基础评价。models/、losses/、metrics/ 分别提供五种基线与两个测试模型的注册、[mse、fft、fft_weighted 损失](losses/README.md)和基础及频域评价入口。验证方法见[集成验收](experiments/A_integration/README.md)。
- experiments/ 按上表分工。results/ 保存实验输出。
- docs/ 保存环境、接口及实验协议。scripts/ 提供检查工具，[tests/](tests/README.md) 包含数据模块单元测试，.github/ 保存协作模板。

## 获取官方代码与环境配置

仓库已公开。受限网盘链接和交接信息仅在小组聊天群私下交换。按交接清单核对任务所需提交。已有克隆可直接在根目录执行最后一行。

```sh
git clone --recurse-submodules https://github.com/Yyhzzj/DSP-CAFE-Project.git
cd DSP-CAFE-Project
git submodule update --init --recursive
```

使用独立 Conda 环境 `cafe_dsp`。首次创建请参照[环境配置与验证](docs/environment.md)，[environment.yml](environment.yml) 引用 [requirements.txt](requirements.txt) 安装依赖。按名称创建后执行 `conda activate cafe_dsp` 后运行下列检查。

```sh
python scripts/check_environment.py
python scripts/check_project.py
python -B -m unittest discover -s tests -v
```

## GitHub 协作

先建 Issue，在个人分支开发，通过 PR 审查后合入 main。遵循[提交规范](CONTRIBUTING.md)，公共接口变动先更新[接口草案](docs/interface_spec.md)。

## 数据、实验运行与结果保存

原始数据放在 data/raw/，处理结果放在 data/processed/，共享来源见[数据说明](data/README.md)。正式图片和超参数待确认。
在仓库根目录运行 `python -B train.py --config configs/smoke_tiny.yaml` 检查训练链路。默认结果为 `results/smoke/<run_id>/` 下的 metrics.csv、summary.json、配置、环境、两份权重与两张图。官方模型、CPU/CUDA 测试及权重读取见[训练框架说明](docs/training_smoke.md)。正式实验仍待确认，遵循[实验协议](docs/experiment_protocol.md)和[保存规则](results/README.md)。
