# 官方 CAFE 实现核验

核验对象为 [JunboKe0619/CAFE 固定快照](https://github.com/JunboKe0619/CAFE/tree/e4bfb3309f81f7400a6dc18f8e38d464867c9fba)，提交 `e4bfb3309f81f7400a6dc18f8e38d464867c9fba`。下文行号均指此版本。验证以二维 RGB 拟合为主，不外推到所有任务。

## 文件索引

| 简称 | 仓库内路径 | 责任范围 |
|---|---|---|
| 说明 | [third_party/CAFE/README.MD](../third_party/CAFE/README.MD) | 第 3–7 行声明论文及 PyTorch 实现，没有列出五种模型的映射 |
| D | [third_party/CAFE/Demo_imagefitting.py](../third_party/CAFE/Demo_imagefitting.py) | 15–77 指标与训练，80–129 参数、数据及构造 |
| U | [third_party/CAFE/utils.py](../third_party/CAFE/utils.py) | 18–77 坐标、读图、单图数据集 |
| M | [third_party/CAFE/model.py](../third_party/CAFE/model.py) | 9–85 编码器，88–129 乘法块及主干，132–195 两种网络 |
| F | [third_party/CAFE/Demo_full_resolution_fitting.py](../third_party/CAFE/Demo_full_resolution_fitting.py) | 39–110 另一套 PSNR、矩形网格与随机取点 |

## 从文件到坐标和 RGB

1. D 117–118 构造 U 63–77 的 `ImageFitting`。U 26–60 的 `img2tensor` 对普通图片执行 `Image.open(path).convert('RGB')`，舍弃透明通道。PIL 图像经 `Resize((sidelength,sidelength))` 强制为正方形，不保留非方形比例。未显式传插值选项。U 29–44 的 MAT 分支取键 img，可能增加通道、移除首个批次维或转 uint8，随后直接传数组给变换。未验证该分支，不能保证与 PNG 等价。
2. U 49–60 的 `ToTensor` 对测试用 8 位 RGB 生成 float32 的 `[3,H,W]`，值为字节值除以 255。默认 `normalize=True` 再按均值和标准差各 0.5 做变换，即 `2p-1`，范围 [-1,1]。CPU 上验证了归一化开启和关闭两种结果。U 69 先 `permute(1,2,0)` 成 HWC，随后重排为 `[H*W,3]`。
3. U 18–23 的 `get_mgrid` 对每个维度使用同一个边长，`linspace(-1,1,steps=sidelen)`，再以 `indexing='ij'` 生成网格，末维堆叠后 `reshape(-1,dim)`。F 45–53 的同名函数允许独立高宽，尽管注释写 x,y，实际调用是 `meshgrid(y,x,...)`。坐标第一列随行向下增加，第二列随列向右增加。
4. 令零基行列为 r,c，H,W 均大于 1 时，`k=r*W+c`，`coords[k]=(2r/(H-1)-1, 2c/(W-1)-1)`。每个轴两端都包括在内。RGB 与网格都先遍历同一行的列，因此 `pixels[k]=image[:,r,c]`。长度 1 的轴按 linspace 单点规则取 -1，无第二端点。F 92–110 同样建立有序全量表，随后用同一组无放回随机下标取坐标与像素，抽样结果不能直接恢复成图。
5. D 52–63 的预测为 `[1,H*W,3]`。仅在单图且顺序未变时可直接 `view(H,W,3)`。评价前用 `p/2+0.5` 转回单位量程，保存时另做裁剪。M 161–163 为线性输出，没有范围保证。

例如 3×4 的第 3、4 号点分别为 (-1,1)、(0,-1)，第 11 号点为 (1,1)。如果交换坐标顺序或误按列展平，中心以外的像素将错配。公共框架必须把 `grid_shape=(H,W)` 与数据一同传递。

## 模型与五种方案

D 120–127 按关键字创建 M 132–152 的 `CAFE_Net`。构造默认值如下，均为源码记录。

```text
in_features=2, out_features=3, rff_mapping_size=88, rff_scale=30.0,
cheb_order=30, hidden_features=0, num_branches=3, hidden_layers=1
```

- M 76–85 的 `RandomFourierEncoder` 使用冻结的随机矩阵 B，投影后拼接正弦与余弦。M 55–73 的 `ChebyshevEncoder` 按各轴递推 T0 至 T(order−1)，要求解包 `B,N,D` 且 D 等于构造输入维度。默认拼接宽度为 2×88+30×2=236，hidden_features 为 0 时采用这个宽度。
- M 88–102、105–129、154–163 的 `forward` 将拼接特征送入并行仿射层，逐元素连乘，经过默认 ReLU 主干和输出线性层。接口为 `[B,N,D] → [B,N,out_features]`。D 使用 B=1。模型可以配置一维输入和输出，但图像入口仍固定为二维 RGB。不能直接传 `[N,D]`。
- M 154–163 只返回最终输出。可对 encoder_rff、encoder_cheb、mult_block、backbone 注册临时前向钩子。拼接结果是局部变量，可取 mult_block 的输入。实测 mult_block 输出为 `[1,12,236]`，钩子在 finally 中移除。

按[论文 §3.2、图 4 和表 4](https://openaccess.thecvf.com/content/CVPR2026/papers/Ke_Content-Aware_Frequency_Encoding_for_Implicit_Neural_Representations_with_Fourier-Chebyshev_Features_CVPR_2026_paper.pdf)区分乘法交互和 Chebyshev 特征。下表是结构映射，未核实训练权重或复现精度。

| 本组名称 | 输入特征及交互 | 此版本可复用的依据 |
|---|---|---|
| MLP | 原始坐标，无乘法 | M 105–129 BackboneMLP 只处理隐藏宽度，缺少完整输入输出映射 |
| RFF | 仅 Fourier，无乘法 | M 76–85 有编码器，未提供独立完整基线 |
| RFF+Chebyshev | 两种特征拼接，无乘法 | M 155–157 有拼接，但随后进入乘法块 |
| CAFE | Fourier 加并行乘法 | M 76–102 有组件，默认网络额外拼入 Chebyshev，不能直接当作该消融 |
| CAFE+ | Fourier 与 Chebyshev 拼接后使用并行乘法 | M 144–163 的默认 CAFE_Net 与此结构对应 |

M 165–195 的 `PE_CAFE_Net` 将随机 Fourier 映射替换为位置编码，仍保留 Chebyshev 和乘法块。默认 D=2、输出 3、N_freqs=10、cheb_order=20、hidden_features=0、num_branches=2、hidden_layers=1。它不是仅凭类名即可指定的第五种模型。其他四项基线的宽度、层数及预算匹配待确认。

## 训练与记录口径

| 项目 | 常规入口实际行为及依据 |
|---|---|
| 数据 | D 83–90、117–129 默认相对当前工作目录的 data/04.png，边长 512，batch_size=1。U 72–77 长度为 1，D 35–37 在循环外只取一次，模型、输入和目标直接调用 cuda。每次更新同一组 262144 点，非随机采样 |
| 更新 | D 39–42、51–54、65–69、88–90 使用 Adam，初始学习率 0.02，CosineAnnealingLR 的 T_max=6001、eta_min=1e-5。全张量均方误差，清梯度、反传、梯度范数裁剪上限 1.0、优化器更新、调度器更新。仅统计 requires_grad 参数 |
| 随机性 | D 23–28 定义 set_seed，但 D 80–129 未调用。M 79 的 RFF 矩阵随机且冻结，必须在构造前固定种子 |
| 评价 | D 15–20、56–63 每 200 步在更新前计算，预测与目标都反归一化，不裁剪。PSNR = −10 log10(MSE01)，其中 MSE01 = 训练 MSE / 4。零误差为正无穷。U 108–122 的另一 psnr 函数未被此入口调用，F 39–42 另加 1e-8 |
| 保存 | D 32–33、60–63、74–77 仅跟踪日志时刻严格更优的预测，裁剪至 [0,1]，乘 255 转 uint8，训练结束后写 results_cafe/best_psnr_{步号四位}_{PSNR两位小数}.png。没有保存模型权重 |
| 计时 | D 49–76 在循环前后取 time.time 差值，含日志与最佳图 CPU 拷贝，不含模型准备和最终 PNG 写盘。未显式同步 CUDA，不能等同于精确 GPU 算时 |

### 论文与脚本的区别

[CVPR 论文 §4、§4.1 和表 1](https://openaccess.thecvf.com/content/CVPR2026/papers/Ke_Content-Aware_Frequency_Encoding_for_Implicit_Neural_Representations_with_Fourier-Chebyshev_Features_CVPR_2026_paper.pdf#page=6)记载使用 Adam，拟合 RFF 尺度为 30，二维任务使用 FINER 提供的 8 张 DIV2K 图像、6000 次迭代，报告约 0.22M 和 0.33M 两档。D 88–101 默认运行 6001 次更新，日志步号 0 到 6000。最后一次日志反映完成 6000 次更新后的参数，最后一次更新没有再评价。日志最佳值也不一定是该步的值。

D 103–108 的较大模型设置只是注释建议，学习率 0.005、分支 3、隐藏层 2、Chebyshev 阶数参数 32、RFF 映射数 96。未把脚本默认学习率、裁剪、图片文件名或尺寸认定为论文全部设置。补充材料中的细节与文件 ID 对应关系待核。本组正式配置仍为 TODO。

## 小规模验证与限制

[运行方法与脚本](../experiments/A_integration/README.md)和[原始输出](../experiments/A_integration/verification.txt)记录本次退出码 0 的检查，环境为 Python 3.11.18、NumPy 2.4.6、torch 2.6.0+cu124、torchvision 0.21.0+cu124、RTX 4060 Laptop GPU。

- check_images 与 check_pixels 逐点检查 3×3 和 3×4 的全部坐标、RGB 及恢复结果。测试用四舍五入恢复原始字节，区别于 D 76 保存时直接截断。常规加载器把 3×4 缩成 3×3，给 U 的 get_mgrid 传二元组触发 TypeError。
- 当前环境缺少 F 14–16 所需的 tqdm、matplotlib。rectangular_dataset 从固定快照提取 F 45–110 三个原始定义，在已有依赖下独立运行，矩形 12 点与随机抽取的 5 对均通过。没有运行 F 完整入口。
- check_models 在 CPU 和 CUDA 上均完成二维前向和反向，梯度有限，224439 个可训练参数。缺少批次维会触发 ValueError，默认网络接收一维数据会触发矩阵维度 RuntimeError。设置两个维度参数为 1 时 `[1,7,1] → [1,7,1]` 通过，PE 变体二维前向通过。
- main 验证 CPU NumPy 与 Tensor 双向转换、单位峰值 PSNR 及零误差。没有运行长训练、频域损失或论文精度评估。公共层的适配规则见[接口规范](interface_spec.md)。
