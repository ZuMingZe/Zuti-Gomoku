五子棋 AI (CPU) — 快速开始
============================

1. 直接运行
   把 GomokuAI.exe、GomokuAI_x64.exe、Zuti-Gomoku1-easy-0.16m.gmk 放在同一个文件夹。
   - 双击 GomokuAI.exe       ：32 位版本，推荐，兼容性最广
   - 双击 GomokuAI_x64.exe   ：64 位版本，供普通 64 位电脑使用
   两个程序读取同一个 Zuti-Gomoku1-easy-0.16m.gmk；不需要安装 Python、PyTorch 或 VC++ 运行库。
   程序默认读取 exe 同目录下的 Zuti-Gomoku1-easy-0.16m.gmk。

2. 操作
   - 点击棋盘交叉点落子。
   - 菜单「游戏」：
       新局 - 我执黑    (Ctrl+B)
       新局 - 我执白    (Ctrl+W)
       新局 - AI 对 AI  (Ctrl+A)
   - 右侧显示当前状态、AI 估值和上一次 CPU 推理耗时。
   - 权重不在 exe 同目录时，可以把权重路径作为第一个参数：
       GomokuAI.exe D:\models\Zuti-Gomoku1-easy-0.16m.gmk

3. 命令行工具
   gmk_infer.exe Zuti-Gomoku1-easy-0.16m.gmk 7,7 7,8 8,8
       按行棋顺序输入 行,列（从 0 开始，黑先），可查看估值、最佳落点和前 5 个候选。
   gmk_selftest.exe Zuti-Gomoku1-easy-0.16m.gmk reference_vectors.bin
       运行规则测试和与 PyTorch 参考输出的数值一致性测试。

4. 模型版本
   权重由 gomoku_15x15_490.pt（训练迭代 490）转换而来。
   网络结构：15x15 棋盘，4 输入平面，32 通道，8 个残差块；BatchNorm 已折叠进卷积层。
   训练参数量 164,330，导出权重元素 163,783。

5. 兼容性与注意事项
   - 面向 Windows 10 及以上；原生 Win32 界面，仅导入 Windows 系统 DLL。
   - 无 AVX/AVX2 要求，SSE2 基线。
   - 本次在 Windows 11 x64 上实测；32 位版本已通过 x64 系统上的 WOW64 运行验证。
     未在真实的 32 位 Windows 10 / ARM64 设备上逐一实测。
   - GUI 的 AI 使用策略 logits 的合法位置最大值，没有在 C++ 中实现训练时的 MCTS 搜索。
   - 本程序未做代码签名；从网络传输后 Windows 可能显示 SmartScreen 提示。

6. 文件
   GomokuAI.exe                        32 位 GUI 主程序
   GomokuAI_x64.exe                    64 位 GUI 主程序
   Zuti-Gomoku1-easy-0.16m.gmk         转换后的模型权重（GMKNET1 格式）
   gmk_infer.exe                       命令行推理工具（32 位）
   gmk_selftest.exe                    自检工具（32 位）
   reference_vectors.bin               PyTorch 参考向量
   screenshot.png                      程序界面截图
   BUILD_REPORT.txt                    构建、哈希和测试报告
   README.txt                          本文件

完整源码、CMake 构建说明和模型转换脚本见项目根目录的 README.md。
