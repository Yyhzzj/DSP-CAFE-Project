# 模型接入

B 负责本目录。构造器一律接受 `input_dim`、`output_dim`，以及下表列出的 `model.params` 关键字参数；坐标输入 `[N, input_dim]`，预测输出 `[N, output_dim]`（无 batch 维）。统一入口：

```python
from models import build_model
model = build_model(name, config, input_dim, output_dim)   # config 就是 yaml 的 model.params
```

`build_model` 会校验三件事：模型名已注册、`config` 不含 `input_dim/output_dim` 覆盖、键集与 [param_fields.py](param_fields.py) 的 `MODEL_PARAM_FIELDS[name]` **完全一致**（多一个少一个都报 `ValueError`）。多出的键不会被默认值悄悄吸收，否则对照组之间会悄悄换了结构。

加一个模型 = 加类 + 加注册 + 加一行键集，三处必须同步。

## 已注册模型

| name | 含义 | 文件 |
|---|---|---|
| `tiny_mlp` | 只给 Trainer 冒烟用的小回归头 | [\_\_init\_\_.py](__init__.py) |
| `official_cafe` | 上游 `CAFE_Net` 原样包一层 | [cafe_adapter.py](../cafe_adapter.py) |
| `mlp` | 纯坐标 MLP，无任何编码（最低基线） | [mlp.py](mlp.py) |
| `rff` | 随机傅里叶特征 + MLP | [cafe.py](cafe.py) |
| `rff_chebyshev` | RFF + 切比雪夫，**不做乘积**（拆掉乘积的消融） | [cafe.py](cafe.py) |
| `cafe` | RFF + 多分支**逐元素乘积**，无切比雪夫（拆掉低频补强的消融） | [cafe.py](cafe.py) |
| `cafe_plus` | RFF + 切比雪夫 + 逐元素乘积（论文 CAFE+） | [cafe.py](cafe.py) |

`model.params` 必需键（唯一来源 `param_fields.py`）：

| name | 必需键 |
|---|---|
| `tiny_mlp` | `hidden_features` |
| `official_cafe` | `hidden_features, rff_mapping_size, rff_scale, cheb_order, num_branches, hidden_layers` |
| `mlp` | `hidden_features, hidden_layers` |
| `rff` | `rff_mapping_size, rff_scale, hidden_features, hidden_layers` |
| `rff_chebyshev` | `rff_mapping_size, rff_scale, cheb_order, hidden_features, hidden_layers` |
| `cafe` | `rff_mapping_size, rff_scale, num_branches, hidden_features, hidden_layers` |
| `cafe_plus` | `rff_mapping_size, rff_scale, cheb_order, num_branches, hidden_features, hidden_layers` |

语义约定：

- `hidden_layers` 只数**隐藏层到隐藏层**的层数，实际 `nn.Linear` 数 = `hidden_layers + 1`（`0` 表示无隐藏层，直接 `in→out`）。
- `hidden_features=0` 表示"自动取编码后宽度 `encoded_dim`"，与上游 `CAFE_Net` 一致；但 `training_config._positive(..., integer=True)` 拒绝 0，**正式 yaml 必须显式写宽度**。
- `rff_scale` 是唯一允许小数的参数。它决定频率矩阵 `B ~ N(0, scale²)`，一维不能照抄图像的 30：`x ∈ [-1,1]` 对应物理时长 `T = n/fs`，有效频率约为 `scale/T`，要覆盖到 `f_max` 需 `scale ≈ f_max·T`。
- 切比雪夫默认**不 clamp**（与上游一致，超出 `[-1,1]` 会外推且 `T_n` 增长很快）；`ChebyshevEncoder(..., clamp=True)` 可开，但不进配置。

## 中间特征接口

编码模型（`rff` / `rff_chebyshev` / `cafe` / `cafe_plus`）与 `mlp` 都实现：

```python
prediction, features = model.forward_with_features(coords, ["encoder_rff", "encoded",
                                                           "mult_block", "backbone"])
```

| 层名 | 内容 | 可用模型 |
|---|---|---|
| `encoder_rff` | `[N, 2M]` 傅里叶特征 | 四个编码模型 |
| `encoder_cheb` | `[N, J·D]` 切比雪夫特征 | `rff_chebyshev`、`cafe_plus` |
| `encoded` | 两个编码器 `cat` 后的结果，即乘积块/投影的输入 | 四个编码模型 |
| `mult_block` | 乘积块输出 `[N, hidden]` | `cafe`、`cafe_plus` |
| `backbone` | backbone 输出 `[N, hidden]`，`out_linear` 之前 | 全部（`mlp` 只有这一项） |

- 特征与 `model(coords)` 来自**同一次前向**，数值逐位相同（`_run` 只跑一遍）。
- 默认 `detach=True`（给频谱分析用，不占显存图）；要反传传 `detach=False`。
- 请求模型上不存在的层一律 `KeyError`，并列出可用层名，不返回空字典。
- 分支级输出（E8.1 那种逐支路谱）用 `model.mult_block.branch_outputs(x)`，或在 `model.mult_block.branches[i]` 上挂 hook。层属性名与上游一致（`encoder_rff`、`encoder_cheb`、`mult_block`、`backbone`、`out_linear`），所以上游的 hook 脚本可以直接搬到这里的模型上，只是不再需要 `.network` 这一层。

## 与上游的一致性

`cafe_plus` 与 `third_party/CAFE/model.py::CAFE_Net` 同构、同参数名、同维度顺序：

- 权重可严格互载（去掉适配层的 `network.` 前缀后 `strict=True` 通过）
- 同权重同输入输出**逐位相同**，6 组结构 × 3 个 seed 全部 `max|abs| = 0.0`
- 证据与复现命令见 [experiments/B_model_tests](../experiments/B_model_tests/README.md)

唯一差异：上游把冻结的频率矩阵建成 `Parameter(requires_grad=False)`（仍进 `model.parameters()`），这里建成 `register_buffer`。`state_dict` 键相同（`encoder_rff.B`），但上游 `parameters()` 会多算 `M·D` 个不可训练量，比参数量时要扣。

## 配置接入

`training_config.validate_config` 原先写死 `fields = "hidden_features"` 并只给 `official_cafe` 加分支，新增模型全部过不了校验。本次改为读 `MODEL_PARAM_FIELDS`（3 行，`tiny_mlp` 与 `official_cafe` 行为不变），属跨目录改动，已在 [B 实验目录的说明](../experiments/B_model_tests/README.md)登记，需与蔡雨含确认后合并。

> （注：部分内容由豆包 AI 生成）