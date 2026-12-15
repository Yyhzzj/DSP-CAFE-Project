# 模型接入

曾洢娜在本目录新增模型文件，构造器接受 input_dim、output_dim 和 model.params 中的关键字参数。将类加入 [MODEL_REGISTRY](__init__.py)，协调更新 training_config.py 中的参数校验。使用 `build_model(name, config, input_dim, output_dim)`。当前仅 tiny_mlp 与 official_cafe 可用。详见[交接清单](../docs/team_handoff.md)。
