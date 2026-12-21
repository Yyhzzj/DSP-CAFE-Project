# 运行结果

批量任务在 `results/gpu_jobs/<runner>/<job_id>/<尝试ID>/` 下单独保存 job.json 和原有 smoke 目录。运行 `python -B scripts/collect_results.py` 汇总。打包、校验、下载及失败重试见[协作指南](../docs/gpu_workflow.md)。本地 results 产物默认不纳入 Git。

默认每次写入 `results/smoke/<run_id>/`，正式实验未来单独写到 formal。run_id 规则见[实验协议](../docs/experiment_protocol.md)。历史输出不重命名、不覆盖。

| 文件 | 使用方式 |
|---|---|
| config.yaml | 实际配置快照，包含解析后的设备 |
| metrics.csv | 初始、日志间隔及末步，step 是已完成的更新数 |
| summary.json | 运行身份、参数量、最佳及末步指标、计时与 Git 来源。git_clean 在创建输出前采集，包含未跟踪文件。缺少 Git 信息时为 null |
| environment.json | Python、依赖、设备和版本记录 |
| best_model.pth、last_model.pth | 默认保存最佳评价点与末步权重、优化器、调度器、步数、种子等 |
| reconstruction.png、residual.png | 默认只为二维任务保存，使用与 best_model.pth 一致的最佳评价点预测（最高 PSNR，同分取最早一步），关闭权重保存时仍按此规则选图，尺寸为实际 grid_shape |

## 频域评价记录

- 唯一可重放配置是 config.yaml 中的 evaluation.frequency 及既有任务和数据字段。公共入口不读取或写入独立的 frequency_config.json。启用时 summary.json 和 environment.json 的 frequency_convention 记录派生单位、半径、频带规则及完整双边 FFT 的 ortho 归一化，仅供追溯。
- 关闭时 metrics.csv 保持旧版 11 列，其中 low_freq_error、mid_freq_error、high_freq_error 为空。启用时共 26 列，包括[18 个频域字段](../metrics/README.md)。一次运行中列名固定。空频段的段均值、零误差的能量占比及目标能量过小的相对误差写为 CSV 空值和 JSON null，checkpoint 中保留 None。
- summary.json 的 best、final 和 checkpoint 的 metrics 保存对应评价点结果。用 step 与 CSV 对齐。零 MSE 的无穷 PSNR 沿用原有 JSON 空值及 mse_zero 原因。一维无参考峰值时仍为 no_reference_peak。

## 图像与计时

显示时先把预测和目标还原到单位量程。重建图显示预测，残差图逐 RGB 通道计算绝对误差 `abs(prediction01-target01)`，无逐图拉伸。两图各自裁剪到 [0,1]，乘 255 四舍五入为 uint8，0 为黑，误差达到 1 的通道饱和。评价在裁剪前完成。elapsed_time 为累计训练与评价耗时，异常时截止最后记录点，wall_time 另计循环及文件输出耗时。

经审查可提交轻量 CSV、JSON、配置和说明。大型权重、数据和中间文件不入库。按[实验归属](../docs/gpu_workflow.md#6-汇总与手动共享)手动上传至已有 Google Drive 目录。仓库已公开，受限链接、包校验值及交接记录仅在小组聊天群私下交换，不提交到 GitHub。上传前排查密钥和私人路径，网盘不另建任务表。
