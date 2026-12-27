# 五子棋 AI (CPU) — 独立 C++ / CMake 版

把训练好的 PyTorch 五子棋模型（`GomokuNet`，15×15 棋盘、4 输入平面、32 通道、8 个残差块）
转换为不依赖 Python/PyTorch 的二进制权重，然后用纯 C++ 在 CPU 上推理，并生成一个原生
Windows 桌面程序。

- **权重文件**：`weights/Zuti-Gomoku1-easy-0.16m.gmk`（GMKNET1 格式，float32，约 0.66 MB）
- **可执行程序**：`dist/GomokuAI.exe`（32 位，通用）、`dist/GomokuAI_x64.exe`（64 位）
- **运行依赖**：只有 Windows 自带的 `KERNEL32/USER32/GDI32/SHELL32`，静态链接 C++ 运行库
- **操作系统**：Windows 10 及以上
- **CPU**：x86/x64 通用 SSE2 基线，不需要 AVX/AVX2，不需要显卡

![五子棋 AI (CPU) 界面](dist/screenshot.png)

## 1. 直接运行

把 `GomokuAI.exe` 和 `Zuti-Gomoku1-easy-0.16m.gmk` 放在同一个目录，双击 `GomokuAI.exe`。

- 默认载入程序同目录下的 `Zuti-Gomoku1-easy-0.16m.gmk`。
- 也可以把权重路径作为第一个命令行参数：
  `GomokuAI.exe D:\models\Zuti-Gomoku1-easy-0.16m.gmk`
- 在「游戏」菜单中选择新局（你执黑 / 你执白 / AI 对 AI），也可以点击交叉点落子。

`dist/GomokuAI.exe` 是 32 位版本，面向 Windows 10/11 的 32 位、64 位以及 ARM64
（x86 兼容层）设备；`dist/GomokuAI_x64.exe` 是 64 位版本，供普通 64 位电脑使用。
两个程序读取同一个 `Zuti-Gomoku1-easy-0.16m.gmk`。32 位版本是兼容性最广的默认推荐。

`dist/` 内还包含：

- `gmk_infer.exe` / `gmk_selftest.exe`：命令行推理与自检工具（均为 32 位，可跨版本使用）；
- `reference_vectors.bin`：PyTorch 参考输出，自检时使用；
- `BUILD_REPORT.txt`：本次构建、哈希与测试结果；
- `README.txt`：随包提供的快速开始说明。

命令行调试工具：

```text
gmk_infer.exe Zuti-Gomoku1-easy-0.16m.gmk 7,7 7,8 8,8
```

按行棋顺序给出 `行,列`（从 0 开始，黑先），程序会输出当前局面的估值、最佳落点和
前 5 个合法候选的 logit。`gmk_selftest.exe` 用于把 C++ 推理结果与 PyTorch 参考输出比对。

## 2. 目录结构

| 路径 | 说明 |
| --- | --- |
| `export_model.py` | 读取 `.pt`、折叠 BatchNorm、导出 `GMKNET1` 权重和 PyTorch 参考向量 |
| `src/gmk_model.h/.cpp` | CPU 推理运行时（卷积、残差块、策略头、价值头）和权重加载器 |
| `src/gomoku.h/.cpp` | 棋盘规则、胜负判定、输入平面编码、AI 选点 |
| `src/main_win32.cpp` | 原生 Win32 GUI（GDI 绘制，无第三方界面库） |
| `src/gmk_infer.cpp` | 命令行推理工具 |
| `tests/selftest.cpp` | 规则测试 + C++/PyTorch 数值一致性测试 |
| `weights/Zuti-Gomoku1-easy-0.16m.gmk` | 转换后的权重 |
| `tests/reference_vectors.bin` | 由 PyTorch 原模型生成的 9 个局面的参考 logits/value |
| `CMakeLists.txt`、`CMakePresets.json` | CMake 构建脚本 |
| `build_all.bat` | 一键构建并测试 x86 + x64 |
| `BUILD_REPORT.txt` | 本次构建环境、哈希、测试和依赖检查报告 |
| `dist/` | 已构建好的可分发文件 |

## 3. 模型转换

转换需要 Python 和 PyTorch（只在“重新导出权重”时需要；编译和运行 C++ 程序都不需要）。
如果训练环境里已经有 torch，直接运行即可：

```powershell
python export_model.py --checkpoint .\gomoku_15x15_490.pt
```

脚本会：

1. 读取 checkpoint 里的 `model` state_dict，严格匹配 `GomokuNet` 结构；
2. 把每个 `Conv2d + BatchNorm2d` 在 eval 模式下折叠成一个带 bias 的卷积；
3. 把卷积核从 PyTorch 的 `OIHW` 排布转成运行时使用的 `OHWI` 排布；
4. 写成 `GMKNET1` 二进制文件；
5. 用**原始 PyTorch 模型**生成测试局面的参考 logits/value，供 C++ 验证。

本次转换的源文件是 `gomoku_15x15_490.pt`（checkpoint 内部名称为
`gomoku_15x15_490`）。训练时模型有 **164,330** 个可训练参数；导出时 BatchNorm 的
547 个可训练参数被折叠进卷积权重/偏置，因此 `.gmk` 中实际存储
**163,783** 个 float32 权重元素（两者都约为 0.16 M）。

### GMKNET1 格式

文件为小端序：

```text
header (40 bytes)
  char[8]   "GMKNET1\0"
  uint32    version = 1
  uint32    header_size = 40
  uint32    board_size = 15
  uint32    in_channels = 4
  uint32    channels = 32
  uint32    blocks = 8
  uint32    value_hidden = 64
  uint32    tensor_count = 44
tensor_count 个张量记录：
  uint32    name_len
  char[]    name（ASCII）
  uint32    ndim
  uint32[]  dims
  uint32    dtype = 0（float32）
  uint64    byte_count
  float32[] data
```

卷积权重形状是 `[out, kh, kw, in]`（即 OHWI），线性层权重形状是 `[out, in]`。
运行时不需要做 BN 计算，也不需要读取 PyTorch 文件格式。

当前 44 个张量为：

- `stem.weight`、`stem.bias`
- `blocks.{0..7}.conv1.weight/.bias`、`blocks.{0..7}.conv2.weight/.bias`
- `policy.conv.weight/.bias`、`policy.out.weight/.bias`
- `value.conv.weight/.bias`、`value.fc1.weight/.bias`、`value.fc2.weight/.bias`

网络前向与训练代码 `../model.py` 完全一致：

1. `stem` 3×3 卷积 + BN + ReLU；
2. 8 个残差块（3×3 卷积 + BN + ReLU + 3×3 卷积 + BN + 残差 + ReLU）；
3. 策略头：1×1 卷积到 2 通道 + BN + ReLU，再 1×1 卷积到 1 通道，得到 225 个 logit；
4. 价值头：1×1 卷积到 1 通道 + BN + ReLU，展平到 225，全连接 64 + ReLU，
   全连接 1 + tanh。

输入平面与训练代码一致，但内存排布改成对 C++ 更友好的 NHWC（每个交叉点连续存 4 个
通道）：`[当前方棋子, 对方棋子, 空位, 上一步落子位置]`。

> 说明：`test.py` 里的 GUI 直接对 225 个策略 logit 取合法位置的最大值，本程序的
> CPU 版本保持这一行为，没有在 C++ 里实现训练代码中的 MCTS 搜索。因此棋力与
> `test.py` 的 GUI 一致，但不是训练时 200 次模拟的完整棋力。

## 4. 从源码构建

要求：Windows 10+、CMake ≥ 3.21、一个 C++17 编译器。推荐 Visual Studio 2022
（“使用 C++ 的桌面开发”工作负载）。运行 `export_model.py` 生成
`weights/Zuti-Gomoku1-easy-0.16m.gmk` 后，执行：

```powershell
# 64 位
cmake --preset vs2022-x64
cmake --build --preset x64-release

# 32 位（兼容性最广）
cmake --preset vs2022-x86
cmake --build --preset x86-release
```

也可以直接双击/运行根目录的 `build_all.bat`，它会依次配置、编译并测试 x86 和 x64。

生成的文件位于：

- `build/x64/bin/GomokuAI.exe`、`gmk_infer.exe`、`gmk_selftest.exe`
- `build/x86/bin/GomokuAI.exe`、`gmk_infer.exe`、`gmk_selftest.exe`
- 构建后会自动把 `weights/Zuti-Gomoku1-easy-0.16m.gmk` 复制到对应 `bin` 目录

运行测试：

```powershell
ctest --preset x64-release
ctest --preset x86-release
```

也可以不使用预设，直接传 CMake 参数：

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_CONFIGURATION_TYPES=Release
cmake --build build --config Release
```

项目也支持 MinGW-w64（`MinGW Makefiles`），构建时使用
`-static -static-libgcc -static-libstdc++` 链接运行库。MSVC 构建则使用 `/MT`
静态运行库，并通过 `app.rc` 嵌入 manifest 和图标。

> MinGW 注意事项：在纯 ASCII 路径下已用 MinGW-w64 GCC 16.1 测试通过。当前工作区
> 的路径包含中文，Dev-Cpp 自带的 MinGW `make`/Ninja 对这类路径处理不完整；这种
> 情况下请使用上面的 MSVC 预设，或把项目复制到纯 ASCII 路径后再用 MinGW 构建。

### 兼容性设计

- Win32 GUI 子系统，仅调用系统自带 DLL，不依赖 MSVC 运行库或任何第三方 DLL；
- 二进制不启用 AVX/AVX2 等新指令集，SSE2 是 Windows 10 x86/x64 的通用底线；
- 32 位版本面向 32 位/64 位 Windows 10、Windows 11，以及 ARM64 Windows 的
  x86 兼容层；64 位版本适用于普通 x64 设备；
- 权重文件和程序均按 Windows 小端序读取，模型推理只用标准 C++17 与 `_wfopen`。

本次构建环境是 Windows 11 x64（i5-12600KF），x64 版本已在本机直接运行验证，
x86 版本已在同一台 x64 机器上通过 WOW64 运行验证。**没有在真实的 32 位 Windows 10
或 ARM64 Windows 设备上实测**；“Windows 10 及以上”的保证来自静态运行库、系统 DLL
依赖分析、Win10 基线 SSE2 指令集和 Win32 API 选择，而不是逐一真机测试。如果目标设备
有特殊的系统裁剪（如 Windows 10 IoT Core ARM32），需要单独确认其能否运行桌面 Win32 程序。

## 5. 数值一致性测试

`gmk_selftest.exe` 会：

- 测试横/竖/两条对角线五连、长连、四连不胜、非法落子、满盘终局等规则；
- 对 9 个参考局面逐一运行 C++ 推理，把 225 个 logits 和 value 与 PyTorch 原模型比较；
- 比较 C++ 选点与 PyTorch 选点是否一致，并校验阈值。

本次 x64 与 x86 构建的结果（测试阈值为 5e-4）：

- 9 个参考局面全部通过；
- 最大 policy logit 绝对误差：`9.54e-06`；
- 最大 value 绝对误差：`1.18e-06`；
- 最佳合法落点与 PyTorch 不一致的数量：0（两种架构均为 0）。

完整记录、文件 SHA256、DLL 依赖等见 `BUILD_REPORT.txt`（根目录及 `dist/` 各一份）。

## 6. 重新导出 / 重新构建的注意事项

- 只用 `export_model.py` 修改了导出权重的来源时，不需要改 C++ 代码；重新运行
  `export_model.py` 后重新构建即可。
- checkpoint 必须包含 `model` 或 `state_dict`，且结构与 `GomokuNet(in_ch=4,c=32,n_blocks=8,board_size=15)` 匹配。
- 如果更换了模型结构（通道数、残差块数量），需要同时修改 `export_model.py` 中的常量和
  C++ 头的相应约束/缓冲区逻辑；当前导出器和运行时只验证 15×15、4 输入平面，
  通道数和残差块数量虽写成参数读取，但 GUI 和棋盘固定为 15×15。
