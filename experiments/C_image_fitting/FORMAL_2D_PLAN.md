# 二维正式实验 v1 · 参数已审核，GPU 队列待批准

唯一有效矩阵位于 configs/formal_2d_v1。旧候选留在历史提交 73dd00e。原五份示例与清单重复，已移除。脚本 generate_formal_matrix.py 仅向不存在的暂存目录生成，禁止直接覆盖。用 python -B experiments/C_image_fitting/generate_formal_matrix.py results/check_matrix 复核。

## 设计与限制

三张图取自固定 CAFE 子模块 e4bfb3309f81f7400a6dc18f8e38d464867c9fba，见 data/formal_images.csv。仅研究用途，不再分发源文件。04.png、0891_half.png、pepper.tiff，分别为 512×512、834×1020、512×512（宽×高）。转 RGB 后 PIL 双线性直接缩至 256、512 方形，第二张会拉伸。输入 [-1,1]，全网格按行展开 (y,x)，评价恢复单位量程。这是缩小图集的复现与扩展，不预设排名。

五模型沿用参数表 2D 约 224k 档，MLP 四隐藏层。每图每尺寸每 seed 42/43/44 形成一个七项区组。五个 MSE 加 CAFE+ fft、fft_weighted，两种比较共同引用同一 CAFE+ MSE。18 区组共 126 次。CUDA FP32、无 AMP、Adam 0.001、无衰减、梯度范数裁剪 1、6000 次更新。每次更新后 cosine 调度，T_max=6000，eta_min=0.00001。第 0 步及每 200 步评价，末步和最大 PSNR 分别报告，禁止跨方法挑选不同步数作为等步对照。

目标及残差能量使用 RGB 三通道正交完整空间 FFT，含 DC。半径 hypot(fy,fx)/sqrt(0.5)，单位 cycles/pixel。边界 1/3、2/3 按公共掩码定义；两尺寸高频点数分别为 19787、79091。原提案高频为空的结论已撤回。加权损失 low/mid/high=1/1/2，mix=0.5；统一走公共损失实现。相对能量容差 1e-12。

## 结果

每组保存 31 个评价点及最佳重建、绝对残差图。ZIP 额外含 band_energy.csv，按 step 和 band 给出目标与残差能量、相对误差、MSE 和 PSNR。残差能量为对应 mse_contribution × 3HW。未定义相对误差为空。按图片、尺寸、种子、相同步对齐三种损失。高频改善 = MSE 基线高频残差能量减待测高频残差能量；低频代价 = 待测低频残差能量减基线；ΔPSNR = 待测减基线。百分比仅在基线非零时计算。用种子配对差值汇总均值及样本标准差。图像为各自 best，不代表同一步。

执行与归档见 docs/image_release.md。不得修改 kind、锁或另建队列运行。已完成的一维实验继续使用原提交和独立副本。
