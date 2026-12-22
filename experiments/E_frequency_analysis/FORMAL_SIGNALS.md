# 正式一维目标信号生成与接口说明

负责人：何宣仪

## 1. 数据定义

统一采样参数：

- 采样点数 N = 1024
- 采样率 Fs = 1024 Hz
- 起始时间 t0 = 0 s
- 采样时间 t[n] = n / Fs，n = 0, ..., 1023
- 频率分辨率 1 Hz
- 模型输入坐标为 [-1, 1] 上包含端点的等间距坐标
- 目标信号保留原始幅值，不进行额外归一化
- 各正弦分量初始相位均为 0 rad

| data_id | 频率（Hz） | 幅值 | 初始相位（rad） |
|---|---|---|---|
| signal_low_3hz_v1 | 3 | 1.0 | 0 |
| signal_mix_3_15_40hz_v1 | 3, 15, 40 | 1.0, 0.5, 0.3 | 0, 0, 0 |

候选频段边界为 10 Hz 和 25 Hz，沿用公共频域评价模块的边界处理规则。

## 2. 公共接口

模块：signal_data.py

调用示例：

```python
from signal_data import make_1d_signal

coords, target = make_1d_signal(
    data_id="signal_mix_3_15_40hz_v1",
    n=1024,
    sample_rate_hz=1024.0,
    device="cpu",
)
```

返回值：

- coords: float32 Tensor，形状 [1024, 1]
- target: float32 Tensor，形状 [1024, 1]
- 两者位于同一指定设备
- 内部复用 datasets.make_1d_coordinates
- 物理时间及正弦计算采用 float64
- 数据生成不依赖随机种子

版本化数据 ID 与固定数据定义绑定。未知 ID 或不匹配的采样参数将触发 ValueError。

## 3. 理论能量

完整双边正交 FFT 下，各频段 MSE 贡献能够相加得到总均方值。

| 数据 | 低频 | 中频 | 高频 | 总均方值 |
|---|---:|---:|---:|---:|
| 低频信号 | 0.5 | 0 | 0 | 0.5 |
| 混合信号 | 0.5 | 0.125 | 0.045 | 0.67 |

## 4. 数值验证

新增 tests/test_signal_data.py。

运行命令：

```powershell
python -B -m unittest discover -s tests -p "test_signal_data.py" -v
```

10 项测试全部通过，包括：

- 数据形状、类型和坐标映射
- 独立数学公式逐元素验证
- 目标频率、幅值及相位恢复
- 非目标谱线检查
- Parseval 定理
- 公共频段评价指标
- 非法配置处理
- 随机种子独立性
- CPU/CUDA 数值一致性

## 5. 公共 Trainer 预检

采用 TinyMLP、MSE、Adam、学习率 0.001、seed 42、CPU，分别训练两种信号 3 步。

| 数据 | 初始 MSE | 末步 MSE | 最大 Parseval 误差 |
|---|---:|---:|---:|
| 低频信号 | 0.75904292 | 0.73845488 | 4.44e-16 |
| 混合信号 | 0.94250917 | 0.92138517 | 2.22e-16 |

两项预检均通过，结果文件保存正常。

本次直接向公共 Trainer 传入自定义信号，不经过旧版 train.smoke_data。公共入口完成注册前，不能通过原 train.py 独立重放这两次预检配置。

预检结果仅用于验证接口，不纳入正式性能比较。

## 6. 待公共框架集成事项

1. 在 train.py 中根据 data_id 调用对应信号生成函数。
2. 保留原 sine_1hz 的生成逻辑与历史 smoke 任务。
3. 在 data/manifest.csv 中登记两个版本化数据 ID。
4. 同步 scripts/check_data.py 中的生成规则及参数校验。
5. 注册后验证公共入口生成的目标与 make_1d_signal 数值一致。
6. 由负责人生成并审查正式实验 YAML，登记 GPU 任务。

两个数据 ID 对应的配置数据参数分别为：

```yaml
data:
  data_id: signal_low_3hz_v1
  n: 1024
  sample_rate_hz: 1024.0
```

```yaml
data:
  data_id: signal_mix_3_15_40hz_v1
  n: 1024
  sample_rate_hz: 1024.0
```

本次 PR 不修改公共 Trainer、原有数据加载入口、数据清单校验或正式训练协议。

## 7. 后续实验规模

短程预实验：五模型、两种信号、seed 42，共 10 次。

正式实验：五模型、两种信号、三个随机种子，共 30 次。

6000 步及固定学习率 0.001 暂作为候选参数，以短程预实验的收敛情况与耗时为依据最终确认。