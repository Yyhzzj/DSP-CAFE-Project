# A · 数据与官方接口核验

## 第三阶段 · 公共数据模块

在仓库根目录使用 cafe_dsp，先运行单元测试，再运行[对照脚本](verify_datasets.py)。下列命令适用于 PowerShell，最后一行只在需要更新记录时使用。

```powershell
python -B -m unittest discover -s tests -v
python -I -B experiments/A_integration/verify_datasets.py
python -I -B experiments/A_integration/verify_datasets.py | Tee-Object -FilePath experiments/A_integration/datasets_verification.txt
```

本次 13 项单元测试通过，含 CUDA 对照，跳过 0 项。CPU 集成验证退出码为 0，[原始输出](datasets_verification.txt)包含 5 条 PASS。3×3 使用官方 utils.ImageFitting，3×4 与 4×3 复用下述提取方式读取全分辨率数据类的有序表。33 个点的坐标和 RGB 均与上游完全一致，恢复 CHW 逐元素一致。4×3 显式缩放到 3×3 与官方结果一致。另以 8 Hz、9 个点核验物理时间从 0.25 秒到 1.25 秒，间隔为 0.125 秒。

## 第二阶段 · 官方接口

蔡雨含负责公共训练框架、数据接口和集成。开发分支为 `feature/trainer`。

在仓库根目录使用已激活的 cafe_dsp，运行以下命令。解释器也可替换为本机该环境的完整路径。

```powershell
python -I -B experiments/A_integration/verify_official.py
```

[脚本](verify_official.py)要求干净且版本匹配的官方子模块。它在临时目录生成带位置标记的 RGB/RGBA PNG，固定 NumPy 和 torch 的测试种子为 0，不更新参数，不写入官方目录。常规 Demo、model 和 utils 直接导入。全分辨率 Demo 的可选依赖不齐，脚本通过 AST 仅提取并执行原文件的三个数据定义，详见[核验报告](../../docs/official_implementation_analysis.md)。

[本次标准输出](verification.txt)首行依次为上游提交、Python、NumPy、torch 和 torchvision 版本。PASS 表示断言通过，EXPECTED 是被验证的限制，SKIP 表示无可用 GPU。未预期异常或断言失败会导致非零退出码。若重新记录，请同时确认退出码和 CUDA 行，日志不属于正式实验结果。
