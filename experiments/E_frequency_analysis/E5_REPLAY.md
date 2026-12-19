# E5 频域评价集成与数据重放说明

负责人：何宣仪（24334042）

## 1. 实验定位

E5 为频域评价模块的独立集成预检，不属于正式模型性能对照实验。

通过临时 FrequencyTrainer 接入频域指标，不修改公共 Trainer、公共数据加载器及配置校验。

## 2. 自定义数据标识

一维信号：`e5_mix_3_15_40_v1`。

- 采样点数：1024。
- 采样率：1024 Hz。
- 目标频率：3、15、40 Hz。
- 目标幅值：1.0、0.5、0.3。

二维图像：`e5_coordinate_rgb_v1`。

- 网格尺寸：16×24。
- 基于公共坐标网格生成自定义 RGB 目标。
- 目标范围：[-1,1]。

数据 ID 与公共 mix、synthetic_rgb 区分。E5 自定义目标须由专用实验入口重放，不使用公共 train.py 的数据加载逻辑。

## 3. 频段边界处理规则

一维候选分界：10、25 Hz。

二维候选分界：归一化径向频率 1/3、2/3。

频率网格与布尔掩码统一在 CPU 上使用 float64 构建，再传输至目标设备。FFT 与误差计算仍在原有设备执行。

边界容差采用 8 倍 float64 机器精度乘以对应边界值。理论临界点附近的舍入误差按照较高频段处理。

频段掩码保持互斥、完整覆盖频率网格。

## 4. 实验输出

除公共训练输出外，E5 保存：

- config.yaml：公共训练配置及自定义数据 ID。
- frequency_config.json：频域评价参数。
- data_recipe.json：版本化数据生成算法及参数。
- replay_reference.pt：实际训练坐标与目标张量。

参考张量用于验证精确数据重放，不作为生成器输入。

## 5. 专用实验入口

首次执行 E5：

`python -B -m experiments.E_frequency_analysis.smoke_frequency_trainer`

重放数据并验证，不训练：

`python -B -m experiments.E_frequency_analysis.smoke_frequency_trainer --replay "RUN_DIRECTORY" --verify-only`

根据已保存的 E5 配置重新执行训练：

`python -B -m experiments.E_frequency_analysis.smoke_frequency_trainer --replay "RUN_DIRECTORY"`

其中 RUN_DIRECTORY 应替换为包含上述配置和参考张量的实际运行目录。

重放适用于当前 E5 固定预检设置，不是通用实验配置加载入口。

## 6. 验收标准

- 坐标形状与 dtype 一致。
- 目标形状与 dtype 一致。
- 坐标通过 torch.equal 检查。
- 目标通过 torch.equal 检查。
- 目标最大绝对误差为 0。
- CPU/CUDA 频段掩码逐元素一致。
- 非法参数被明确拒绝。
- 无定义指标返回 None；数值溢出或非有限指标抛出 FloatingPointError。

## 7. 历史结果说明

旧版 E5 输出未保存完整数据生成配置及原始目标张量，因此不能对历史张量执行直接的逐元素重放验证。

新版保留原始目标生成逻辑，重新运行 E5，并保存实际训练输入进行后续验证。

本次修复不覆盖历史运行结果，不新增正式实验参数。

频段边界仍为现阶段测试与探索实验设置，正式实验参数由小组统一确认。

## 8. 回归测试

`python -B -m unittest discover -s tests -v`

新增测试覆盖一维和二维临界频率、CPU/CUDA 掩码一致性、数据精确重放、参数类型校验及数值溢出检测。

实验输出及权重保存在本地，不提交大体积结果文件。