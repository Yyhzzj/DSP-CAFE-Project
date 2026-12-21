# 数据管理

GPU 任务从 [manifest.csv](manifest.csv) 核对文件与合成规则。两台电脑使用相同的仓库相对路径，下载后执行 `python -B scripts/check_data.py`。只提交清单和说明，数据通过已授权渠道取得。登记和校验方法见[协作指南](../docs/gpu_workflow.md)。

原始数据用 raw/，大型处理数据用 processed/，不直接提交。正式图片、信号、预处理参数和数据授权仍待确认。后续按 data_id 登记来源、许可、版本、原始尺寸、校验值和共享位置。

二维配置 data 包含 data_id、data_path、grid_shape=[H,W]、normalize。相对路径以运行工作目录为准，建议始终从项目根目录运行。data_path 为 null 时使用人工 RGB 网格。更换图片请同步更新 ID，勿沿用 synthetic_rgb。坐标顺序是 (y,x)，必须保留完整行优先排列和处理后尺寸。

一维使用 data_id、n、sample_rate_hz。测试入口生成 1 Hz 正弦，采样时间单位为秒。真实参考峰值属于 evaluation，不从模型坐标猜测时间。
