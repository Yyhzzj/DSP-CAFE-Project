# 运行结果

默认每次写入 `results/smoke/<run_id>/`，正式实验未来单独写到 formal。run_id 规则见[实验协议](../docs/experiment_protocol.md)。历史输出不重命名、不覆盖。

| 文件 | 使用方式 |
|---|---|
| config.yaml | 实际配置快照，包含解析后的设备 |
| metrics.csv | 初始、日志间隔及末步，step 是已完成的更新数 |
| summary.json | 运行身份、参数量、最佳及末步指标、计时与 Git 来源。git_clean 在创建输出前采集，包含未跟踪文件。缺少 Git 信息时为 null |
| environment.json | Python、依赖、设备和版本记录 |
| best_model.pth、last_model.pth | 默认保存最佳评价点与末步权重、优化器、调度器、步数、种子等 |
| reconstruction.png、residual.png | 默认只为二维任务保存，使用与 best_model.pth 一致的最佳评价点预测（最高 PSNR，同分取最早一步），关闭权重保存时仍按此规则选图，尺寸为实际 grid_shape |

显示时先把预测和目标还原到单位量程。重建图显示预测，残差图逐 RGB 通道计算绝对误差 `abs(prediction01-target01)`，无逐图拉伸。两图各自裁剪到 [0,1]，乘 255 四舍五入为 uint8，0 为黑，误差达到 1 的通道饱和。评价在裁剪前完成。elapsed_time 为累计训练与评价耗时，异常时截止最后记录点，wall_time 另计循环及文件输出耗时。

经审查可提交轻量 CSV、JSON、配置和说明。大型权重、数据和中间文件不入库。使用 Google Drive 时记录共享路径及校验值，移除密钥和私人路径。
