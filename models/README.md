# 模型接入

B 负责本目录。构造器一律接受 `input_dim`、`output_dim`，以及下表列出的 `model.params` 关键字参数；坐标输入 `[N, input_dim]`，预测输出 `[N, output_dim]`（无 batch 维）。统一入口：

```python
from models import build_model
model = build_model(name, config, input_dim, output_dim)   # config 就是 yaml 的 model.params
```

公共工厂和 YAML 共用 `validate_model_params`。模型名须已注册，`config` 的键必须与 [param_fields.py](param_fields.py) 的 `MODEL_PARAM_FIELDS[name]` 完全一致，维度单独传入。详见[参数范围及计数规则](../docs/interface_spec.md#模型模块)。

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

- `hidden_layers` 是非负整数。MLP 有这么多个隐藏块和一个输出头，0 时直接线性读出。编码模型按此值构造主干块，0 时仍保留编码、投影或乘积块、输出头。`tiny_mlp` 不接收层数。
- 四个编码模型和 `official_cafe` 支持 `hidden_features=0` 自动选编码宽度。`mlp` 和 `tiny_mlp` 必须显式指定正整数宽度。
- `rff_scale` 是正有限数，决定频率矩阵的分布 `B ~ N(0, scale²)`。一维模型的输入是归一化坐标，物理频率分析应使用实际采样率。验收表中的数值仅供 smoke 使用。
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
| `encoded` | 投影或乘积的输入，有切比雪夫时拼接两路编码，否则仅使用 RFF | 四个编码模型 |
| `mult_block` | 乘积块输出 `[N, hidden]` | `cafe`、`cafe_plus` |
| `backbone` | backbone 输出 `[N, hidden]（零层 MLP 为 [N, input_dim]）`，`out_linear` 之前 | 全部（`mlp` 只有这一项） |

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

通过[配置示例](../configs/README.md)替换模型段，按[公共集成验收](../experiments/A_integration/README.md)检查参数预算、梯度、频域日志与重载。

> （注：部分内容由豆包 AI 生成）
