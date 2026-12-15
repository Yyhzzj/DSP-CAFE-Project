# 基础测试

在项目根目录使用 cafe_dsp 运行 `python -B -m unittest discover -s tests -v`。数据测试只用临时 PNG 和人工张量，覆盖网格、逐点颜色、图像恢复、梯度、采样时间和非法输入。CUDA 不可用时 unittest 会打印跳过原因。

仓库结构用 `python scripts/check_project.py` 检查。与固定子模块的逐元素对照见[集成验证](../experiments/A_integration/README.md)。
