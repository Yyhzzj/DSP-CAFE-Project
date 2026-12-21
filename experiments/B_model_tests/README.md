# B_model_tests

B 负责五种模型实现、官方一致性核验与参数量预算，本次实现已进入 main。本目录是模型侧的验收证据；配置与结果口径按[实验协议](../../docs/experiment_protocol.md)。

## 交付清单

| 位置 | 内容 |
|---|---|
| [models/](../../models/) | `mlp` / `rff` / `rff_chebyshev` / `cafe` / `cafe_plus` 五个模型，注册表与参数表 |
| [models/param_fields.py](../../models/param_fields.py) | 每个模型的 `model.params` 必需键集（`build_model` 与配置校验共用） |
| [tests/test_models.py](../../tests/test_models.py) | 32 项模型测试（编码器数值、乘积块、结构、官方对拍、特征接口、梯度连通） |
| [verify_parity.py](verify_parity.py) | 同权重逐位对拍，退出码可入 CI |
| [build_param_table.py](build_param_table.py) / [param_table.csv](param_table.csv) | 参数量预算与匹配宽度 |
| [run_smoke_models.py](run_smoke_models.py) / [runs.csv](runs.csv) | 五模型 × 一维/二维走公共 Trainer 的链路记录 |
| [parity_report.md](parity_report.md) | 对拍方法与逐例数据 |

## 复现

```sh
git submodule update --init --recursive
python -B -m unittest discover -s tests -p test_models.py -v
python -B -m unittest discover -s tests -v
python -B experiments/B_model_tests/verify_parity.py
python -B experiments/A_integration/verify_models.py
# 以下两条会改写原始 CSV，仅在有意重新生成原始记录时使用
# python -B experiments/B_model_tests/build_param_table.py
# python -B experiments/B_model_tests/run_smoke_models.py
```

从仓库根目录运行。同权重检查和公共验收默认不改写 CSV。公共训练产物位于临时目录，`--record` 仅更新 A 目录的独立验收表。

## 结论一：`cafe_plus` 与上游逐位一致

6 组结构 × 3 个 seed，`max|abs| = 0.0`，`load_state_dict(strict=True)` 通过。详见 [parity_report.md](parity_report.md)。因此：

论文对照中将 `cafe_plus` 作为与上游同构的基线。`official_cafe` 用于交叉验证。上游的冻结 Parameter 在本地以 buffer 保存，加载适配器权重时需去掉 `network.` 前缀。

## 结论二：参数量预算（`param_table.csv`）

锚点取仓库默认结构（`M=88, J=30, branches=3, depth=1`，宽度自动 = `encoded_dim`）：

- 二维（2→3）：**224,439**，与预检日志的 22 万一致
- 一维（1→1）：**170,775**（切比雪夫项随输入维数降到 `30×1`）

脚本在 8 到 2000 的偶数宽度中逐个搜索，选可训练参数量最接近相应基准的一项。

| 维 | 模型 | 深度 | 宽度 | 可训练参数 | 比值 |
|---|---|---|---|---|---|
| 2D | cafe_plus（=上游） | 1 | auto=236 | 224,439 | 1.000 |
| 2D | mlp | 4 | 272 | 224,403 | 1.000 |
| 2D | rff | 1 | 392 | 224,619 | 1.001 |
| 2D | rff_chebyshev | 1 | 368 | 224,115 | 0.999 |
| 2D | cafe | 1 | 276 | 223,839 | 0.997 |
| 1D | cafe_plus（=上游） | 1 | auto=206 | 170,775 | 1.000 |
| 1D | mlp | 4 | 238 | 171,361 | 1.003 |
| 1D | rff | 1 | 334 | 171,343 | 1.003 |
| 1D | rff_chebyshev | 1 | 322 | 170,983 | 1.001 |
| 1D | cafe | 1 | 226 | 171,535 | 1.004 |

两条必须在正式记录里写清楚的前提：

1. **MLP 使用 4 个隐藏层，其余主干 1 层。** 仅用一个隐藏层时，二维 MLP 的可训练参数为 6H+3，在搜索上限 H=2000 时仅有 12003 个。正式比较须披露深度差异。
2. **可训练参数比值约为 0.997–1.004。** 固定编码维度和分支数，允许少量预算偏差。

## 结论三：五模型都能走通公共链路（`runs.csv`）

用 `param_table.csv` 的宽度，五模型 × 一维/二维各跑 5 步 `train.prepare` + `Trainer.fit`，全部产出 `metrics.csv` / `summary.json` / 检查点：

| 任务 | 模型 | 宽度 | 可训练参数 | 第 5 步 mse | psnr |
|---|---|---|---|---|---|
| image | mlp | 272（深4） | 224,403 | 0.056178 | 12.504 |
| image | rff | 392 | 224,619 | 0.048463 | 13.146 |
| image | rff_chebyshev | 368 | 224,115 | 0.039622 | 14.021 |
| image | cafe | 276 | 223,839 | 0.068075 | 11.670 |
| image | cafe_plus | 236 | 224,439 | 0.065124 | 11.863 |
| signal | mlp | 238（深4） | 171,361 | 1.568742 | n/a |
| signal | rff | 334 | 171,343 | 0.121765 | n/a |
| signal | rff_chebyshev | 322 | 170,983 | 0.702696 | n/a |
| signal | cafe | 226 | 171,535 | 0.017384 | n/a |
| signal | cafe_plus | 206 | 170,775 | 0.017537 | n/a |

**这十行只能证明"能跑通"，不能当结论。** 5 步、8×12 的合成图、单频正弦，任何排序都还没有意义；一维里 `cafe` 的 0.017 只是前 5 步降得快。正式结论要等 C 的图像实验和 E 的一维实验，用约定的步数和同 seed 跑完再比。一维 `psnr` 为 `n/a` 是因为 signal 任务 `reference_peak: null`，公共评价按约定不给绝对值量程的 PSNR。

## 给 E 的特征接口

先用 `model.feature_names()` 查询实际层名，再用 `forward_with_features(coords, layers)` 提取。MLP 只提供 backbone。RFF 与 CAFE 的 encoded 只有傅里叶特征，含 Chebyshev 时才拼接两种编码。乘积块逐支路输出可用 `model.mult_block.branch_outputs(x)` 获取。

## 待协调

| 事项 | 说明 |
|---|---|
| 参数校验与接口 | 工厂和配置共用校验。适用模型可选自动宽度与零层，见[接口](../../docs/interface_spec.md#模型模块)及[测试说明](../../tests/README.md) |
| 复测 | [独立验收](../A_integration/README.md)对两种任务都启用频域指标，使用各自的频域 YAML。图像学习率与原 runs.csv 使用的 smoke_cafe.yaml 不同 |
| 计数 | 本地冻结 B 为 buffer，官方 B 为冻结 Parameter。预算只计可训练参数，详见[统计口径](../../docs/interface_spec.md#参数量与冻结矩阵) |
| `mlp` 深度 | 表里用深度 4，需组内确认是否接受"基线以深度换宽度" |
| 正式宽度与预算 | 一维/二维是否都用 `M=88, J=30`，还是按 C 的图像分辨率另定 |

> （注：部分内容由豆包 AI 生成）
