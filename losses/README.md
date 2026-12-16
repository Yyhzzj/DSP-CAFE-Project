# 损失接入

当前仅 `build_loss("mse", {})` 可用。郭旭娇在本目录接入后续损失，同步 validate_loss 和 build_loss。Trainer._objective 统一调用 [loss_inputs](__init__.py)，MSE 走 flat，未来按 input_layout 选 signal 或 image，损失内部不再恢复网格。具体维度与责任见[接口约定](../docs/interface_spec.md)。
