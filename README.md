# Zuti-Gomoku

一个五子棋 AI 项目，包含 PyTorch 自我对弈/训练代码，以及可选的纯 C++ CPU 推理与 Windows 桌面程序。

## 项目组成

- `model.py`：15×15 五子棋棋盘、神经网络、规则对手、MCTS 与训练流程。
- `test.py`：Tkinter 图形界面对弈演示。
- `gomoku_15x15_*.pt`：训练 checkpoint（随仓库提供）。
- [`finall_pt/`](finall_pt/README.md)：C++17/CMake 推理器、Win32 GUI、模型导出脚本及详细构建/测试说明。

## Python 训练与演示

建议使用 Python 3.10+。安装 PyTorch（按设备选择 CPU 或 CUDA 版本）和 NumPy：

```powershell
python -m pip install numpy torch
```

训练入口和参数见 `model.py`。Tkinter 通常随 Windows Python 安装提供。启动 GUI：

```powershell
python test.py
```

> 注意：GUI 当前在 `test.py` 中固定加载 `gomoku_15x15_3030.pt`。若仓库中没有此文件，请修改该处 checkpoint 路径，指向现有的 `gomoku_15x15_*.pt` 文件。

## C++ / Windows 版本

请参阅 [`finall_pt/README.md`](finall_pt/README.md)，其中包含模型导出、MSVC/CMake 构建、命令行推理以及数值一致性测试说明。快速概览：

```powershell
cd finall_pt
python export_model.py --checkpoint ..\gomoku_15x15_490.pt
cmake --preset vs2022-x64
cmake --build --preset x64-release
ctest --preset x64-release
```

需要 Windows 10+、CMake 3.21+、Visual Studio 2022 C++ 工具链；重新导出权重时还需要 PyTorch。

## 仓库内容

仓库保留训练 checkpoint 和 C++ 推理所需的模型权重/测试数据；Python 缓存及 CMake/Visual Studio 构建中间文件由 `.gitignore` 排除。

## License

当前源目录未包含许可证文件。使用、修改或再分发前，请先确认项目及训练模型的授权，并按需添加许可证。
