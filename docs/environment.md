# 开发环境实测

2026-12-15，Windows PowerShell。当前终端未激活 Python，直接运行下列五条 python 命令均因找不到命令而失败。改用已有解释器的完整路径逐条复测。未安装或升级软件，团队正式环境待确认。

```sh
python --version
python -m pip --version
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python -c "import torch; print(torch.version.cuda)"
python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
nvidia-smi
git --version
```

环境 | Python | pip | torch | CUDA 可用 | 构建 CUDA | 设备
---|---|---|---|---|---|---
3dgs | 3.10.21 | 26.2.1 | 2.7.1+cu128 | True | 12.8 | NVIDIA GeForce RTX 4060 Laptop GPU
机器学习课程 Conda | 3.14.7 | 26.2.1 | 2.14.1+cpu | False | None | CPU
本机 Python313 | 3.13.3 | 25.0.1 | 2.6.0+cpu | False | None | CPU
数字信号处理课程 Conda | 3.14.7 | 26.2.1 | 未安装 | 未取得 | 未取得 | 未取得

数字信号处理环境三次导入均报 ModuleNotFoundError。nvidia-smi 显示驱动 576.88、驱动支持 CUDA 12.9，查询显存总量为 8188 MiB。Git 为 2.55.0.windows.5。

## 依赖核验

上游 README.MD 指明 PyTorch，未发现 requirements 或环境清单。检查 Demo_imagefitting.py、model.py、utils.py 得到 torch、torchvision、NumPy、SciPy 和 Pillow。其他脚本另见 matplotlib、cv2、tqdm、pandas、skimage、mcubes、torch.func 等导入，具体任务依赖及兼容版本待确认。

本次检查使用 D:\conda_envs\3dgs\python.exe。pip list 另见 torchvision 0.22.1+cu128、torchaudio 2.7.1+cu128、NumPy 2.2.6、SciPy 1.15.3、Pillow 12.3.0、opencv-python 5.0.0.93、tqdm 4.70.1。图像拟合相关第三方库导入通过。未运行上游训练或验证全部任务。
