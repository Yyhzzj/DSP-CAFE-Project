# CAFE 独立开发环境

本项目使用独立环境 cafe_dsp。用 conda env list 查看环境。若已有按路径创建的环境，请用 conda activate 后接实际路径激活，无需重建。在编辑器中选择下方 sys.executable 输出的解释器。

## 日常使用

在支持 Conda 的 PowerShell 中进入仓库根目录，执行以下命令。先检查解释器路径，若与目标环境不符就停止。

```powershell
conda activate cafe_dsp
python -c "import sys; print(sys.executable)"
python -m pip check
python scripts/check_environment.py
python scripts/check_project.py
```

未激活时，可使用 conda run -p "环境实际路径" python 运行上述检查。

## 首次创建

仅在目标环境不存在时执行。先运行 `conda env list` 并核对名称和路径。若已有同名环境或目标目录，请停下核对，避免覆盖。Windows x64 下在项目根目录执行，保留 [environment.yml](../environment.yml) 和 [requirements.txt](../requirements.txt) 的相对位置。

```powershell
conda env create --name cafe_dsp --file environment.yml
conda activate cafe_dsp
```

本机首次安装分两步完成。下面给出等效分步方式，与上面的 YAML 创建方式二选一。Conda 提供 Python 和 pip，pip 从 PyPI 和 PyTorch 官方 cu124 索引安装依赖。两个 PyTorch 包的版本后缀固定为 `+cu124`。如果下载失败，请保留错误信息并停止。

```powershell
conda create --name cafe_dsp --no-default-packages --copy python=3.11.18 pip=26.2.2
conda activate cafe_dsp
python -I -m pip --isolated install --timeout 120 -r requirements.txt
```

## 依赖范围

核对官方 CAFE 提交 `e4bfb3309f81f7400a6dc18f8e38d464867c9fba`。README.MD 说明使用 PyTorch，未指定库版本。以下版本来自本机，requirements.txt 固定直接依赖，传递依赖由 pip 解析。

| 入口 | 导入依赖（省略标准库） |
|---|---|
| model.py | torch、numpy |
| utils.py | torch、torchvision.transforms、PIL（Pillow）、scipy.io、numpy |
| Demo_imagefitting.py | torch、numpy、PIL、本地 model 和 utils |
| 项目工具 | PyYAML 读取配置，pytest 可用，当前回归套件使用 unittest |

本环境覆盖二维图像拟合，未为 3D、NeRF 或其他示例额外安装专用包。

## 2026-12-15 本机验证

| 项目 | 实测结果 |
|---|---|
| 系统与解释器 | Windows x64，Python 3.11.18，pip 26.2.2 |
| PyTorch / torchvision | 2.6.0+cu124 / 0.21.0+cu124 |
| CUDA | PyTorch 构建版本 12.4，torch.cuda.is_available() 为 True，GPU 张量求和通过 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB，驱动 576.88 |
| 数值和图像 | NumPy 2.4.6，SciPy 1.17.1，Pillow 13.0.0 |
| 配置和测试 | PyYAML 6.0.5，pytest 9.2.0 |

已核对上述包的导入路径均位于新环境。PyYAML 能解析 environment.yml 和 configs/template.yaml。pip check 未发现依赖冲突，requirements.txt 离线试算显示全部满足。正式开发环境最初分步创建。第五阶段另外用 `conda env create --prefix <全新临时路径> --file environment.yml` 重建，使用独立解释器核验依赖来源、pip check 和环境脚本，13 项数据测试及 TinyMLP CPU、CUDA 两项训练与重载测试均通过。没有复制已有环境。此记录覆盖 Windows x64 和上述显卡，其他系统、CPU 专用轮子与其他驱动未验证。项目结构检查通过，model、utils、Demo_imagefitting 均从官方子模块导入。

### 官方 GPU 单步检查

在仓库根目录运行，输出保存到唯一的临时目录。使用官方自带样例，仅检查环境与执行流程，不指定正式实验图片、分辨率、学习率或训练步数。

```powershell
$out = Join-Path $env:TEMP ("cafe-smoke-" + [guid]::NewGuid().ToString("N"))
python -E -s -B third_party/CAFE/Demo_imagefitting.py --data_dir third_party/CAFE/data/04.png --img_size 32 --total_steps 1 --steps_til_summary 1 --save_dir $out
```

实测完成前向、反向和优化器更新，退出码为 0，输出 PNG 重新读取为 32×32 RGB。模型有 224439 个可训练参数。首次前向日志为 Loss 0.145051、PSNR 14.4054 dB，记录于参数更新前，随机初始化会影响数值。此检查不评价收敛效果。

## 历史参考

旧记录中的 `3dgs` 使用 Python 3.10.21、PyTorch 2.7.1+cu128、torchvision 0.22.1+cu128 和 CUDA 12.8 构建。该环境仅供历史对照，CAFE 的安装与验证均使用独立环境。
