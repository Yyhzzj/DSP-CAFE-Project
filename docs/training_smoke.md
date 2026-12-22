# 公共训练框架与频域评价

本页只说明 kind=smoke。[pilot 预实验](pilot_v1.md)使用独立清单。以下所有配置都是接口测试用例，不指定正式图片、模型规模、优化参数或复现目标。固定官方提交为 `e4bfb3309f81f7400a6dc18f8e38d464867c9fba`。

## 在仓库根目录运行

使用已激活的 cafe_dsp。官方用例需要按 [README](../README.md) 获取子模块。

```powershell
python -B train.py --config configs/smoke_tiny.yaml --device cpu
python -B train.py --config configs/smoke_cafe.yaml --device auto
python -B train.py --config configs/smoke_frequency_signal.yaml --device cpu
python -B train.py --config configs/smoke_frequency_image.yaml --device cpu
python -B -m unittest discover -s tests -v
```

可选 `--device cpu|cuda|auto` 和 `--output-dir 路径` 覆盖 YAML。auto 优先 CUDA，显式指定不可用的 CUDA 会报错。--output-dir 设置根目录，程序再追加 kind 和 run_id。默认输出到 results/smoke 下带 UTC 时间、任务、模型、种子及随机后缀的独立目录。日志和权重均留在各次运行目录，重跑不覆盖。测试套件使用临时目录自动清理权重。

## 频域评价预检

新增两份候选配置均调用公共 Trainer。将上面两个频域命令的 cpu 换为 cuda 可检查 GPU。没有频域配置的 MSE 示例继续跳过 FFT。启用时在 evaluation.frequency 同时指定 boundaries、relative_energy_tol，详见[配置说明](../configs/README.md)和[字段定义](../metrics/README.md)。

| 用例 | 数据和边界 | 本次 CPU / CUDA 末步 frequency_mse |
|---|---|---|
| smoke_frequency_signal | 128 点、128 Hz 采样的 1 Hz 正弦，10 和 25 Hz | 0.75092658 / 0.75092656 |
| smoke_frequency_image | 8×12 归一化 RGB，归一化径向频率 1/3 和 2/3 | 0.08387039 / 0.08387039 |

两组 TinyMLP 每次更新 5 步，评价步为 0、2、4、5。每次评价只做一次模型前向。频域评价计入评价耗时，不参与梯度、损失或最佳步选择。对照三段 mse_contribution 之和与 mse，并检查 parseval_error、config.yaml 重载及两份权重的指标。上述结果仅用于连通性检查。

## E5 专用数据重放

一维混合信号 `e5_mix_3_15_40_v1` 和二维图像 `e5_coordinate_rgb_v1` 使用独立的数据生成规则。通用 `validate_config()` 仍接受这些 ID。公共 `prepare()` 调用 `smoke_data()` 时会在生成数据前拒绝所有以 `e5_` 开头的 ID，避免用公共测试目标替代 E5 目标。

将 `RUN_DIRECTORY` 替换为包含 `config.yaml`、`data_recipe.json`、`frequency_config.json` 和 `replay_reference.pt` 的原始运行目录。以下命令仅校验坐标和目标，去掉 `--verify-only` 可继续重放训练。详见 [E5 重放说明](../experiments/E_frequency_analysis/E5_REPLAY.md)。

```powershell
python -B -m experiments.E_frequency_analysis.smoke_frequency_trainer --replay "RUN_DIRECTORY" --verify-only
```

## 配置与输入

[小网络配置](../configs/smoke_tiny.yaml)和[官方配置](../configs/smoke_cafe.yaml)展示基础字段。公共工厂支持两个旧测试模型和[五种基线](interface_spec.md#模型模块)。严格检查字段、维度、数值范围、选项及文件存在性。正式模板 configs/template.yaml 仍保留待定项，不能直接传给本入口。

- experiment 指定 kind、experiment_name、seed 和 task_type。种子为 32 位无符号整数。在生成数据和构造模型前设定 Python、NumPy、torch CPU 与 CUDA 种子，关闭 cuDNN benchmark 并设 deterministic。不同硬件、软件或非确定性算子仍可能造成数值差异。
- model 指定 name、input_dim、output_dim 和 params。用[配置说明](../configs/README.md)选择模型，隐藏宽度等构造参数放在 params。官方配置额外记录 RFF、Chebyshev、乘法分支及主干参数。适配层仅添加和移除第 0 维，直接调用上游 CAFE_Net（CAFE+ 结构）。
- image 任务维度为 2→3。data.grid_shape 是处理后的 [H,W]。data_path 为 null 时完整取 (y,x)，生成 RGB 测试目标 (y,x,y×x)，normalize=false 时转为单位量程。也可传本地测试图片路径，按指定尺寸读取并展平。相对路径从运行目录解析，重跑需保持源图一致。
- signal 测试可复制 Tiny 配置，将 task_type 改为 signal、两维参数均改为 1，并把整个 data 替换为 `{data_id: sine, n: 13, sample_rate_hz: 16}`。按真实时间（起点 0 秒）生成 1 Hz 正弦测试信号。可选 evaluation.reference_peak 为正的固定参考峰值。没有峰值时不推断峰值。
- training 支持 adam 或 sgd，未列出的优化器选项使用记录版本的 PyTorch 默认值。scheduler 为 cosine（T_max=num_steps，eta_min=0）或 null。grad_clip 为正的全局梯度范数上限或 null，关闭裁剪时仍检查非有限梯度。log_interval 和 num_steps 是正整数。

- data.data_id 用于目录和汇总，使用字母、数字、下划线或短横线。loss 接受 [mse、fft、fft_weighted](../losses/README.md)，evaluation.metrics 要求 mse 和 psnr 各出现一次，图像 evaluation.reference_peak 固定填 null。未注册的模型、损失和指标会报错。
- output.root 是结果根目录。save_checkpoint 和 save_images 默认测试配置均为 true，分别控制两份权重及两张图。信号无图像输出。device.device 为 cpu、cuda 或 auto。

## 调用和步数语义

```python
from train import prepare
from training_config import load_config

config = load_config("configs/smoke_tiny.yaml")
trainer, coords, target = prepare(config)
history = trainer.fit(coords, target)
print(trainer.output_dir)
```

自定义模型可直接构造 `Trainer(model, optimizer, criterion, config, scheduler=None)`。调用方先设种子、准备匹配的设备和优化器，提供与模型一致的配置。每次独立实验重新构造模型、优化器、调度器和 Trainer。fit 接受有序完整的归一化网格和同设备 float32 目标，形状见[接口规范](interface_spec.md)。输入需确保颜色与坐标顺序一致。当前日志使用首个参数组的学习率，调度器按每步无参数调用。

step=0 为初始评价，不更新。每次训练切回 train 模式，清梯度、前向、检查形状、调用当前配置的损失函数、反向、检查梯度和裁剪、更新参数，随后推进调度器一次。step 是已完成的更新数。在整除 log_interval 的步及末步切至 eval，禁用梯度，重新预测。历史中的 train_mse 代表当前权重在训练量程下的全网格误差，区别于这次更新前用于求梯度的 loss。learning_rate 为此次更新使用的值，第 0 步为初始值，checkpoint 中优化器保存下一步的值。elapsed_time 为累计秒数，含初始评价、训练、调度和周期评价，每段起止同步 CUDA，排除数据准备、CSV 写入和权重写盘。

图像评价将归一化的预测与目标分别映射为 p/2+0.5，未归一化时直接使用。按照官方常规入口计算全通道 mse 及 −10 log10(mse)，不裁剪、不加 epsilon。信号 mse 使用原幅值，指定参考峰值 A 时 PSNR 为 10 log10(A²/mse)，缺省时返回 None 和 no_reference_peak。最佳图像取评价点中最高 PSNR，信号取最低 MSE，同分保留最早一步。初始状态参与选择。

## 运行文件与恢复

| 文件 | 内容 |
|---|---|
| config.yaml | 应用命令行覆盖与自动选卡后的配置，可重新传入入口 |
| environment.json | 实际设备、请求设备、GPU、软件及 CUDA 构建版本、Git 提交与运行前工作区状态、子模块提交、模型类和参数量 |
| metrics.csv | step、loss、train_mse、mse、psnr、psnr_reason、learning_rate、elapsed_time，每次评价刷新。loss 直接调用当前 criterion，频域关闭时三个预留字段留空，开启时写入全部 18 个频域字段 |
| summary.json | run_id、状态、实际更新数、种子、模型及数据标识、损失、参数量、Git 版本与清洁状态、耗时、selection、best 与 final。有参考峰值且 MSE 为零时，PSNR 在计算和 CSV 中为正无穷，汇总写入 `psnr=null` 和 `psnr_reason="mse_zero"`。信号缺少参考峰值时仍记录 `no_reference_peak` |
| best_model.pth / last_model.pth | 模型、优化器及调度器状态，step、seed、metrics 和 model_config，先写临时文件再替换 |
| reconstruction.png / residual.png | 使用与 best_model.pth 同一评价点的预测，显示规则见[结果说明](../results/README.md) |

适用于公共入口的内置 smoke 配置，使用可信的本地 checkpoint 做末步推理：

```python
from pathlib import Path
import torch
from train import prepare
from training_config import load_config

run = Path("替换为运行目录")
cfg = load_config(run / "config.yaml")
trainer, coords, target = prepare(cfg)
state = torch.load(run / "last_model.pth", map_location="cpu", weights_only=True)
trainer.model.load_state_dict(state["model"])
trainer.model.eval()
with torch.no_grad():
    prediction = trainer.model(coords)
```

训练循环内遇到异常或键盘中断，保留已有日志及最佳权重，在 summary.json 记录 failed 或 interrupted、异常、已完成更新数和最后日志点，并重新抛出。未完成的训练不会伪造正常末步。当前没有自动断点续训或恢复全套随机数状态。

## 2026-12-15 验收记录

使用 Python 3.11.18、PyTorch 2.6.0+cu124、RTX 4060 Laptop GPU。两个测试模型各在 8×12 人工网格上执行 5 次更新，记录步号 0、2、4、5。以下均为测试值，不能用于正式模型排名。

| 测试 | 设备 | 初始 train_mse | 末步 train_mse | 末步 mse | 末步 PSNR (dB) |
|---|---|---:|---:|---:|---:|
| TinyMLP | CPU | 0.50436139 | 0.33548155 | 0.08387039 | 10.76391 |
| TinyMLP | CUDA | 0.50436139 | 0.33548158 | 0.08387039 | 10.76391 |
| CAFE_Net | CPU | 0.33254299 | 0.26049790 | 0.06512447 | 11.86256 |
| CAFE_Net | CUDA | 0.33254299 | 0.26049793 | 0.06512448 | 11.86256 |

四组均验证参数更新、有限梯度、调度器状态、最佳和末步 checkpoint 加载，末步重载前后在同设备上推理逐元素相等。四次单独的命令行运行也核验了目录隔离与二维默认的八个输出文件。另测了最佳步与末步不同、无参考峰值、精确匹配、非法输入、异常损失和中断。
