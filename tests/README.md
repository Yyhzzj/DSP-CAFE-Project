# 基础测试

运行 `python -B -m unittest discover -s tests -p "test_*fft*.py" -v` 验证均匀损失等价性、共享掩码、加权目标、布局及非法设置。test_fft_integration.py 对一维与矩形 RGB 的三种损失执行公共 CAFE+ 训练，按双精度参考核对预测与可训练参数梯度，并重载最佳和末步权重。

[GPU 协作测试](test_gpu_workflow.py)覆盖清单与路径、干跑、配对、数据与状态散列、真实子进程、重试、日志汇总和 ZIP 往返。使用 `python -B -m unittest discover -s tests -p test_gpu_workflow.py -v` 单独运行。临时目录与实际任务隔离。工作流单元测试隔离了当前工作树的版本变化，真实固定版本命令行检查见[A 组记录](../experiments/A_integration/README.md)。

在项目根目录使用 cafe_dsp 运行 `python -B -m unittest discover -s tests -v`。数据测试只用临时 PNG 和人工张量，覆盖网格、逐点颜色、图像恢复、梯度、采样时间和非法输入。CUDA 不可用时 unittest 会打印跳过原因。

仓库结构用 `python scripts/check_project.py` 检查。与固定子模块的逐元素对照见[集成验证](../experiments/A_integration/README.md)。

运行 `python -B -m unittest discover -s tests -p test_trainer.py -v` 单独验证训练框架。测试会运行 TinyMLP 和官方 CAFE_Net 的真实优化步骤，需要初始化子模块，临时输出自动清理。详见[训练与重载说明](../docs/training_smoke.md)。

[交接测试](test_handoff.py)验证八段配置、注册错误、损失布局与梯度、指标空值、异常、目录唯一性和最佳模型的矩形 RGB 输出及零误差汇总。测试不会重写历史结果。全量测试入口和四条链路见[团队交接](../docs/team_handoff.md)。

## 五模型与二维图像集成

[test_models.py](test_models.py) 覆盖编码、乘积、同权重输出、特征与梯度。[test_model_config.py](test_model_config.py) 覆盖工厂与配置的参数范围、零宽度与零层、非法类型及旧配置。以下独立验收在 unittest 之外运行，需初始化固定子模块。

```sh
python -B experiments/B_model_tests/verify_parity.py
python -B experiments/A_integration/verify_models.py
python -B experiments/C_image_fitting/verify_rectangular_and_range.py
python -B experiments/C_image_fitting/verify_best_reconstruction_and_paired.py
```

[公共验收记录](../experiments/A_integration/README.md)说明设备、参数与检查点核对方式。[二维验证](../experiments/C_image_fitting/README.md)分别覆盖矩形量程、零误差和最佳重建、配对条件。后一个脚本固定 CPU。
