# 与上游 CAFE_Net 的同权重一致性

固定上游提交：`e4bfb3309f81f7400a6dc18f8e38d464867c9fba`（`git submodule status` 可核）。上游 `third_party/CAFE` 不修改，只读。

## 方法

1. 同 seed 分别构造 `models.cafe.CAFEPlusNet(**case)` 与 `cafe_adapter.OfficialCafeAdapter(**case)`；
2. 把适配层 `state_dict` 去掉 `network.` 前缀后 `load_state_dict(..., strict=True)` 装进我们的模型——键名、张量形状有任何漂移都会直接失败，不会被 `strict=False` 掩盖；
3. 同一批坐标（`[64, D]`，`U(-1,1)`，seed 固定）各自前向，取 `max|ours - upstream|`；
4. 要求 `0.0`，不做容差放宽。

复现：

```sh
python -B experiments/B_model_tests/verify_parity.py    # 退出码非 0 即不一致
python -B -m unittest tests.test_models -v              # 含同一组断言的回归测试
```

## 结果（6 组结构 × 3 个 seed = 18 次，全部 0.000e+00）

| 用例 | 输入→输出 | M | J | 分支 | 宽度 | 深度 | max abs |
|---|---|---|---|---|---|---|---|
| `1d-minimal` | 1→1 | 3 | 2 | 3 | 6 | 1 | 0.0 |
| `2d-auto-width` | 2→3 | 6 | 4 | 3 | auto | 1 | 0.0 |
| `cheb-order-1+single-branch` | 2→3 | 5 | 1 | 1 | 9 | 0 | 0.0 |
| `two-branches` | 2→3 | 5 | 3 | 2 | 7 | 2 | 0.0 |
| `deep-3` | 1→2 | 4 | 6 | 4 | 11 | 3 | 0.0 |
| `yaml-default-88-30` | 2→3 | 88 | 30 | 3 | 236 | 1 | 0.0 |

覆盖的边界（这些是最容易抄错的地方）：`J=1`（切比雪夫只剩 `T0`）、`num_branches=1`（乘积退化为单支路线性）、`hidden_layers=0`（无隐藏层）、`hidden_features=0`（自动取 `encoded_dim`）、一维与二维、多输出通道、以及仓库 yaml 的默认宽度。

## 一个真实踩到的坑（记录给复现用）

切比雪夫的输出顺序。上游是**维优先**：`[T0(y),T1(y),…,T_{J-1}(y), T0(x),…,T_{J-1}(x)]`。第一版实现写成了**阶优先**：`[T0(y),T0(x),T1(y),T1(x),…]`。

- `D = 1` 时两种顺序完全相同，单点/一维 smoke 全部通过；
- `D = 2` 时直接错，但形状仍是对的 `[N, 2J]`，参数加载也不报错——只有逐位对拍能发现。

`tests/test_models.py::ChebyshevTests.test_dimension_major_layout` 现在把这个顺序钉死（逐维重建递推并检查列位置），上游对拍再从外部兜一层。

## 参数量

| | 可训练参数 |
|---|---|
| 二维锚点（`M=88, J=30, hidden=236, 深度1`，即 `configs/smoke_cafe.yaml`） | 224,439 |
| 一维锚点（同结构，`hidden` 自动 = `176 + 30` = 206，输出 1） | 170,775 |
| 同结构下我们的 `cafe_plus` | 与上面两个数完全相等 |

上游 `model.parameters()` 比我们多 `M·D` 个（二维 176、一维 88），因为冻结频率矩阵在上游是 `Parameter`、这里是 buffer。比较参数量时必须扣掉这一项，`tests/test_models.py::OfficialParityTests.test_parameter_budget_matches` 就是在断言这条关系。

> （注：部分内容由豆包 AI 生成）