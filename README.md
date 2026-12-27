# Zuti-Gomoku

A Go-like AI project, including PyTorch self-play/training code, as well as optional pure C++ CPU inference and Windows desktop program.

## Project composition

- `model.py`: 15×15 Go board, neural network, rule-based opponent, MCTS, and training process.
- `test.py`: Tkinter graphical interface chess demo.
- `gomoku_15x15_*.pt`: Training checkpoints (provided with the repository).
- [`finall_pt/`](finall_pt/README.md): C++17/CMake inference engine, Win32 GUI, model export script, and detailed build/test instructions.

## Python Training and Demonstration

It is recommended to use Python 3.10 or later. Install PyTorch (select CPU or CUDA version according to your device) and NumPy:

```powershellpython -m pip install numpy torch```

The training entry point and parameters can be found in `model.py`. Tkinter is usually provided with the Windows Python installation. To launch the GUI:

```powershellpython test.py```

> Note: The GUI currently loads `gomoku_15x15_3030.pt` in `test.py` by default. If this file does not exist in the repository, please modify the checkpoint path here to point to an existing `gomoku_15x15_*.pt` file.

## C++ / Windows version

Please refer to [`finall_pt/README.md`](finall_pt/README.md), which contains instructions for model export, MSVC/CMake build, command-line inference, and numerical consistency testing. A quick overview:

```powershellcd finall_ptpython export_model.py --checkpoint ..\gomoku_15x15_490.ptcmake --preset vs2022-x64cmake --build --preset x64-releasectest --preset x64-release```

Requires Windows 10+, CMake 3.21+, Visual Studio 2022 C++ toolchain; PyTorch is also required for re-exporting weights.

## Warehouse contents

The repository retains the training checkpoints and model weights required for C++ inference, as well as test data; Python caches and intermediate files generated during CMake/Visual Studio builds are excluded from `.gitignore`.

