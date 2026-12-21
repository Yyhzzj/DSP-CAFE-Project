# B_model_tests

B 负责五种模型实现、官方一致性核验与参数量预算，分支 `feature/models`。本目录是模型侧的验收证据；配置与结果口径按[实验协议](../../docs/experiment_protocol.md)。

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
python -B -m unittest tests.test_models -v        # 32 项，CUDA 用例在无卡机器跳过
python -B -m unittest discover -s tests           # 全仓库 108 项
python -B experiments/B_model_tests/verify_parity.py
python -B experiments/B_model_tests/build_param_table.py
python -B experiments/B_model_tests/run_smoke_models.py
```

三个脚本都从仓库根启动，只读 `configs/` 的 smoke yaml 当模板，输出写临时目录，唯一落盘产物是本目录的两个 csv。

## 结论一：`cafe_plus` 与上游逐位一致

6 组结构 × 3 个 seed，`max|abs| = 0.0`，`load_state_dict(strict=True)` 通过。详见 [parity_report.md](parity_report.md)。因此：

**`cafe_plus` 就是上游 `CAFE_Net`，不是"另一组模型"。** 论文复现组（C）用 `official_cafe` 还是 `cafe_plus` 是同一件事；真正要互相比较的是 `cafe_plus` / `cafe` / `rff_chebyshev` / `rff` / `mlp` 这五条，差在"图里有没有乘积""乘积前有没有高频+低频两条编码"。

## 结论二：参数量预算（`param_table.csv`）

锚点取仓库默认结构（`M=88, J=30, branches=3, depth=1`，宽度自动 = `encoded_dim`）：

- 二维（2→3）：**224,439**，与预检日志的 22 万一致
- 一维（1→1）：**170,775**（切比雪夫项随输入维数降到 `30×1`）

各基线用二分宽度对齐到同一预算：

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

1. **`mlp` 用深度 4 换宽度。** 深度 1 时 `2H + 3H` 最多到一万量级（`H=1600` 也只有 9,603），结构上够不到 22 万。若组内要求全部深度 1，MLP 就只能当弱基线，结论里必须注明。
2. **比值 0.997–1.004 是"预算匹配"，不是"完全等参"。** 精确等参要动编码维度（`M`、`J`）或分支数，那会改变被比较的结构本身，比留 0.3% 的差更脏。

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

`forward_with_features(coords, layers)` 可用层名：`encoder_rff`、`encoder_cheb`、`encoded`、`mult_block`、`backbone`（`mlp` 只有 `backbone`）。`encoded` 就是两个编码器 `cat` 后的张量，等价于 E8.1 里用 pre-hook 抓的 `encoded`，可以直接取，不必再挂 hook。逐支路谱用 `model.mult_block.branch_outputs(x)`。所有层名与上游模块属性名一致（`encoder_rff`/`encoder_cheb`/`mult_block`/`backbone`/`out_linear`），E 现有脚本把 `model.network.` 前缀去掉即可迁移。

## 待协调

| 事项 | 说明 |
|---|---|
| `training_config.py` 参数校验（3 行） | 原实现写死 `fields = "hidden_features"` 且只给 `official_cafe` 加分支，其余四个模型过不了 `validate_config`。已改为读 `MODEL_PARAM_FIELDS`；`tiny_mlp` 与 `official_cafe` 行为不变，全量 108 项测试通过。跨目录改动，需蔡雨含确认后合并 |
| `docs/interface_spec.md` 模型章节 | 仍写"只注册 tiny_mlp 和 official_cafe…正式注册名待评审"，现五个名字已落地，建议同步 |
| `tests/README.md` | 建议补一行 `test_models.py` 的说明（模型侧测试） |
| `mlp` 深度 | 表里用深度 4，需组内确认是否接受"基线以深度换宽度" |
| 正式宽度与预算 | 一维/二维是否都用 `M=88, J=30`，还是按 C 的图像分辨率另定 |

> （注：部分内容由豆包 AI 生成）