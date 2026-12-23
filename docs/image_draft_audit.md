# 二维候选矩阵审查，未授权运行

基线 51165fa，PR #16 55e1e1229a246bc38dc5121579fc68c5142ec0c8。135 个新增文件，未合并。将 PR 的 configs/formal_2d_v1 导出到独立目录，从项目根执行
`python -B -m scripts.audit_image_draft <导出的formal_2d_v1目录>`。仅静态核对候选矩阵和实际 CPU 初始化，不能代替批准签名或正式调度预检。

## 审查结果

- 临时目录重生成 126 份 YAML 语义一致，manifest 逐行一致。三图 × 两尺寸 × 三种子 × 七方案。90 个 MSE，另各 18 个 FFT 和加权 FFT。清单内无重复。目录另有五份模型名 YAML，与 img04 256 seed42 的 MSE 重复，建议移到 examples。生成器写模式覆盖已有文件且不清理过期项，冻结前改为新目录生成并拒绝碰撞。precheck_five_models.py 用旧 pilot 的 CPU 20 步，仅打印参数量，未覆盖草案调度和 FFT。
- 按参数表实构 MLP 224403、RFF 224619、RFF+Chebyshev 224115、CAFE 223839、CAFE+ 224439，最大相对锚点差 0.2674% 以内。MLP 四隐藏层，其余主干一层，计算量不等。编码模型冻结 B 为 88×2 buffer，计入状态散列。126 项按模型和 seed 重建，18 个三损失组逐组除 loss 其余配置相同且初态一致。模型排序仅作待检验假设。
- 草案文档写 eta_min=1e-5，全部 YAML 和生成器均未写，仍会取 0。新增 training.eta_min 仅支持 cosine，有限数值且在 [0, learning_rate]，缺省不改快照。T_max=num_steps，每次更新后调度，末次更新后到下限。与官方 6001 周期有区别。待批准后同步生成器和配置。
- manifest 缺少 runner、数据哈希、固定提交及初态等，不能作为调度队列。现有 formal 仅批准一维，严禁修改 kind 冒充 smoke 或 pilot。

## 候选数据登记

上游 JunboKe0619/CAFE 子模块 e4bfb3309f81f7400a6dc18f8e38d464867c9fba。标识前加 formal_ 即草案 data_id。以下为宽×高、模式、字节、SHA256。

    img04 third_party/CAFE/data/04.png (512, 512) RGB 489856 0f8447d16f3ca8bf1e0d3b11d6b589c1d382e489b04c346ed40619a29599e313
    img0891 third_party/CAFE/data/0891_half.png (834, 1020) RGB 1691991 84a3cf53b5e7ca4119b8f91f3ef8bc8b6a86f629d7fa01916dfde71fa5e585cc
    pepper third_party/CAFE/data/pepper.tiff (512, 512) RGB 786572 676c21edcc56b517ebd54764d6026d2befe7e15014ec3f0c9e6f2ce1d9ad74bf

三图实读 RGB，PIL 双线性直接缩放至方形，归一化 [-1,1]，行优先 (y,x)。0891_half 的 H×W 为 1020×834，方形拉伸改变几何。仓库来源可核实，DIV2K、SIPI 原始映射及再分发许可尚需王添悦提供依据。批准后将三条相对路径、字节、散列、来源及授权写入 data/manifest.csv；04 与 p1_upstream04 共用原文件，避免重复存储。

## 拟议准入与归档

独立二维白名单，默认拒绝，保持一维路径不变。批准后锁定整表、YAML、数据及代码散列。干净检出并验证子模块、精确队列路径、runner、设备、job_id 与配置映射。调度前及 worker 更新前再核验实际状态含 buffer、数据和优化器。相同图、尺寸、seed 构成七任务调度块，仅 CAFE+ 三项使用同一 pair_group。每项唯一 job_id 和 run_id，已完成复用须核对全部身份，失败保留现场。
按批准步数和间隔核对含零点轨迹、best/last 重放及最佳重建图和残差图。用 pack_result 和 collect_results，逐包 CRC、大小、SHA256，job_id__run_id.zip。五模型与唯一 MSE 基线归 02_Image_Fitting/formal，另两项归 03_FFT_Optimization/formal 并引用基线 ID。共享清单仅在 GitHub。

## 预检与预算

实测 CUDA 三图两尺寸加载、img04 seed42 五模型两尺寸共十次无梯度前向，输出有限且初始化与 CPU 相符。未试训候选学习率。221 项回归通过，含 3 项新增及原一维测试，绘图使用独立 Matplotlib 3.10.3。

建议另批独立 pilot，先 256 后 512，同初态对比 0.001 和 0.02，先 20 步检查非有限值，再观察 300 步及重复尖峰。用独立探针保留候选 6000 周期，避免短周期混淆。记录裁剪前梯度范数、实际 LR、MSE、PSNR、频段误差、首步与稳态同步耗时、allocated/reserved 和可用显存。非有限、OOM 即停，异常反弹先复核。权重未定前不跑加权组。

历史 img04 300 步七项累计耗时按 20 倍外推，每块 256 约 17.64 分钟，512 约 62.30 分钟。各九块共 11.99 GPU 小时；历史峰值 allocated 最大约 627/2421 MiB。按 manifest 图片顺序再按 seed 排九块，蔡取 512 前五与 256 后四，何取其余，约 6.37/5.62 小时。按历史整项耗时直接放大作保守情景约 15.57 GPU 小时，双机约 8.16 小时。两机同速假设，启动、评估间隔、散热和写盘影响需实测修订。

待王添悦及负责人确认图片与许可、拉伸、分辨率、seed、步数、评价间隔、LR、调度下限与周期、裁剪；郭旭娇确认 FFT 权重、mix、频段边界与评价口径；曾洢娜复核结构预算，双机负责人确认排班。本文不冻结任何候选值。
