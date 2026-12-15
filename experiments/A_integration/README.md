# A · 官方接口核验

蔡雨含负责公共训练框架、数据接口和集成。开发分支为 `feature/trainer`。

在仓库根目录使用已激活的 cafe_dsp，运行以下命令。解释器也可替换为本机该环境的完整路径。

```powershell
python -I -B experiments/A_integration/verify_official.py
```

[脚本](verify_official.py)要求干净且版本匹配的官方子模块。它在临时目录生成带位置标记的 RGB/RGBA PNG，固定 NumPy 和 torch 的测试种子为 0，不更新参数，不写入官方目录。常规 Demo、model 和 utils 直接导入。全分辨率 Demo 的可选依赖不齐，脚本通过 AST 仅提取并执行原文件的三个数据定义，详见[核验报告](../../docs/official_implementation_analysis.md)。

[本次标准输出](verification.txt)首行依次为上游提交、Python、NumPy、torch 和 torchvision 版本。PASS 表示断言通过，EXPECTED 是被验证的限制，SKIP 表示无可用 GPU。未预期异常或断言失败会导致非零退出码。若重新记录，请同时确认退出码和 CUDA 行，日志不属于正式实验结果。
