# 基础测试

在项目根目录使用 cafe_dsp 运行 `python -B -m unittest discover -s tests -v`。数据测试只用临时 PNG 和人工张量，覆盖网格、逐点颜色、图像恢复、梯度、采样时间和非法输入。CUDA 不可用时 unittest 会打印跳过原因。

仓库结构用 `python scripts/check_project.py` 检查。与固定子模块的逐元素对照见[集成验证](../experiments/A_integration/README.md)。

运行 `python -B -m unittest discover -s tests -p test_trainer.py -v` 单独验证训练框架。测试会运行 TinyMLP 和官方 CAFE_Net 的真实优化步骤，需要初始化子模块，临时输出自动清理。详见[训练与重载说明](../docs/training_smoke.md)。

[交接测试](test_handoff.py)验证八段配置、注册错误、损失布局与梯度、指标空值、异常、目录唯一性和最佳模型的矩形 RGB 输出及零误差汇总。测试不会重写历史结果。全量测试入口和四条链路见[团队交接](../docs/team_handoff.md)。
