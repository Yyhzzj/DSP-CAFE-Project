# 官方代码版本

2026-12-15 核验 [JunboKe0619/CAFE](https://github.com/JunboKe0619/CAFE)，远端 HEAD 和初始化时检出的分支均为 main。父仓库以 Git 子模块 third_party/CAFE 固定提交 `e4bfb3309f81f7400a6dc18f8e38d464867c9fba`。递归克隆后处于 detached HEAD 属正常情况。

README.MD 确认这是论文的 PyTorch 实现。根目录包含 model.py、utils.py、utils_3d.py、图像拟合等 Demo 脚本、data/ 和 nerf/。未发现独立许可文件或 README 授权条款，复用和再分发权限待确认。依赖见[环境记录](environment.md)。

## 获取与核验

```sh
git clone --recurse-submodules <项目仓库地址>
cd DSP-CAFE-Project
git submodule update --init --recursive
git submodule status
git ls-files --stage third_party/CAFE
git -C third_party/CAFE remote get-url origin
git -C third_party/CAFE rev-parse HEAD
git -C third_party/CAFE status --short
git ls-remote --symref https://github.com/JunboKe0619/CAFE HEAD
```

索引模式应为 160000，索引哈希、子模块 HEAD 和本文记录应一致，工作树应干净。最后一行查询上游最新版本，可能随时间变化。更新指针须单独评审并同步本文。
