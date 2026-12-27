import sys
import torch
from pathlib import Path


def count_from_obj(obj):
    # 1. 直接就是模型
    if hasattr(obj, "parameters"):
        params = list(obj.parameters())
        total = sum(p.numel() for p in params)
        trainable = sum(p.numel() for p in params if p.requires_grad)
        return total, trainable, "model"

    # 2. state_dict：键对应 Tensor
    if isinstance(obj, dict):
        tensor_values = [v for v in obj.values() if torch.is_tensor(v)]

        if tensor_values:
            total = sum(v.numel() for v in tensor_values)
            trainable = sum(
                v.numel() for v in tensor_values if v.requires_grad
            )
            return total, trainable, "state_dict"

        # 3. checkpoint：常见保存结构
        for key in ("model", "model_state_dict", "state_dict", "net"):
            if key in obj:
                total, trainable, kind = count_from_obj(obj[key])
                return total, trainable, f"checkpoint['{key}']"

    raise ValueError(
        "无法识别文件结构。若保存的是自定义模型对象，"
        "需要提供模型定义并在脚本中重建模型。"
    )


def main():
    if len(sys.argv) < 2:
        print("用法：python count_params.py model.pt")
        return

    path = Path(sys.argv[1])
    if not path.is_file():
        print(f"文件不存在：{path}")
        return

    print(f"文件：{path.name}")
    print(f"大小：{path.stat().st_size / 1024 / 1024:.3f} MiB")

    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
        total, trainable, source = count_from_obj(obj)
    except Exception as e:
        print(f"读取失败：{e}")
        print(
            "如果文件是整个模型对象，请把你的模型类复制到本文件，"
            "然后按注释重建模型。"
        )
        return

    print(f"识别类型：{source}")
    print(f"总参数量：{total:,}")
    print(f"可训练参数：{trainable:,}")
    print(f"冻结参数：{total - trainable:,}")
    print(f"参数量：{total / 1e6:.4f} M")
    print(f"参数量：{total / 1e9:.9f} B")

    print("\n按纯权重体积粗略估算：")
    print(f"FP32：约 {path.stat().st_size / 4 / 1e6:.2f} M")
    print(f"FP16/BF16：约 {path.stat().st_size / 2 / 1e6:.2f} M")
    print(f"INT8：约 {path.stat().st_size / 1 / 1e6:.2f} M")
    print("注意：.pt 还可能包含优化器、元数据等，文件大小不等于纯权重大小。")


if __name__ == "__main__":
    main()
