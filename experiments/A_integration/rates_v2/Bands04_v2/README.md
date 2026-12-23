# 给郭旭娇、王添悦的频带核验 · 候选边界

PR #16 的 §7 需纠正。fftfreq 的单位是 cycles/pixel。公共 make_2d_frequency_masks 以 hypot(fy,fx)/√0.5 得到 0 到 1 的半径。若同一坐标除以 √2，最大值只有 0.5，必然没有半径达到 2/3 的点。只有先把两轴都乘 2，才可以再除以 √2。

这里仅复查既有 pilot 的 1/3、2/3。PIL 双线性方形重采样，RGB 从 [-1,1] 换回 [0,1]，每通道空间完整 FFT，ortho，双精度累加。含 DC 和排除 DC 都核对了 Parseval。去 DC 等价于各通道独立减均值，分母随之变化。energy.csv 的 bins 为二维频点数，不乘 3，excluded 去掉原点，bin_percent 按有效点数；energy 按 RGB 求和，energy_percent 按该图该口径总能量。高频点 256 为 19787，512 为 79091，占比均约 30%。六组目标高频能量比例含 DC 为 0.0132%–0.0806%，去 DC 为 0.0707%–0.4509%。

residual.csv 只比较 04.png 第 300 步 40 个模型与学习率条件，例子为 256 CAFE 0.001。高频目标占总目标能量仅 0.03249%，但高频残差占总残差 14.92%，贡献 MSE 2.139e-5。前者来自 |FFT(target)|²，后者来自 |FFT(prediction-target)|²。high_freq_error 是带内均值，high_mse_contribution 用全谱元素数作分母，high_error_share 用残差总能量作分母，high_relative_energy_error 用目标带内能量作分母。目标能量小不能推出提高该带权重无效。权重、mix、边界仍待讨论，不据此调整。
