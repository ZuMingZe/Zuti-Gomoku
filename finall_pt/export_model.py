#!/usr/bin/env python3
"""Convert a PyTorch Gomoku checkpoint into the dependency-free GMKNET1 format.

The C++ runtime (src/gmk_model.cpp) folds BatchNorm at export time, so the
runtime only needs float32 weights.  This script can also generate reference
vectors from the original PyTorch model for verifying the C++ implementation.

Example:
    python export_model.py --checkpoint gomoku_15x15_490.pt \
        --output weights/Zuti-Gomoku1-easy-0.16m.gmk \
        --reference tests/reference_vectors.bin
"""

from __future__ import annotations

import argparse
import hashlib
import random
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BOARD_SIZE = 15
IN_CHANNELS = 4
CHANNELS = 32
N_BLOCKS = 8
VALUE_HIDDEN = 64
CELLS = BOARD_SIZE * BOARD_SIZE

MODEL_MAGIC = b"GMKNET1\0"
MODEL_VERSION = 1
MODEL_HEADER_SIZE = 40
REFERENCE_MAGIC = b"GMKVEC1\0"
REFERENCE_VERSION = 1

ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Network definition (must match ../model.py and the C++ runtime)
# ---------------------------------------------------------------------------
class ResidualBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.residual_block = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )

    def forward(self, x):
        return F.relu(self.residual_block(x) + x, inplace=True)


class GomokuNet(nn.Module):
    def __init__(self, in_ch: int = IN_CHANNELS, c: int = CHANNELS,
                 n_blocks: int = N_BLOCKS, board_size: int = BOARD_SIZE):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList([ResidualBlock(c) for _ in range(n_blocks)])

        self.p_conv = nn.Conv2d(c, 2, 1, bias=False)
        self.p_bn = nn.BatchNorm2d(2)
        self.p_out = nn.Conv2d(2, 1, 1)

        self.v_conv = nn.Conv2d(c, 1, 1, bias=False)
        self.v_bn = nn.BatchNorm2d(1)
        self.v_fc1 = nn.Linear(board_size * board_size, VALUE_HIDDEN)
        self.v_fc2 = nn.Linear(VALUE_HIDDEN, 1)

    def forward(self, x):
        batch = x.size(0)
        h = self.stem(x)
        for block in self.blocks:
            h = block(h)
        p = F.relu(self.p_bn(self.p_conv(h)), inplace=True)
        p = self.p_out(p).view(batch, -1)
        v = F.relu(self.v_bn(self.v_conv(h)), inplace=True).view(batch, -1)
        v = F.relu(self.v_fc1(v), inplace=True)
        v = torch.tanh(self.v_fc2(v)).view(batch)
        return p, v


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------
def extract_state_dict(obj):
    if isinstance(obj, dict):
        for key in ("model", "model_state_dict", "state_dict", "net"):
            value = obj.get(key)
            if isinstance(value, dict) and value and all(torch.is_tensor(v) for v in value.values()):
                return value
        if obj and all(torch.is_tensor(v) for v in obj.values()):
            return obj
    raise ValueError(
        "无法识别 checkpoint 结构：需要包含 model/state_dict 的字典，或纯 state_dict。"
    )


def load_model(path: Path) -> tuple[GomokuNet, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model" in checkpoint and isinstance(checkpoint["model"], dict):
        state_dict = checkpoint["model"]
    else:
        state_dict = extract_state_dict(checkpoint)

    state_dict = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }
    model = GomokuNet()
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, checkpoint if isinstance(checkpoint, dict) else {}


# ---------------------------------------------------------------------------
# BatchNorm folding
# ---------------------------------------------------------------------------
@torch.no_grad()
def fuse_conv_bn(conv_weight: torch.Tensor, conv_bias: torch.Tensor | None,
                 bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (weight, bias) equivalent to conv followed by BN in eval mode."""
    weight = conv_weight.detach().to(torch.float64)
    scale = bn.weight.detach().to(torch.float64) / torch.sqrt(
        bn.running_var.detach().to(torch.float64) + float(bn.eps)
    )
    if conv_bias is None:
        bias = torch.zeros((weight.shape[0],), dtype=torch.float64)
    else:
        bias = conv_bias.detach().to(torch.float64)
    fused_weight = weight * scale.reshape(-1, 1, 1, 1)
    fused_bias = (bias - bn.running_mean.detach().to(torch.float64)) * scale \
        + bn.bias.detach().to(torch.float64)
    return fused_weight.to(torch.float32).contiguous(), fused_bias.to(torch.float32).contiguous()


def conv_to_ohwi(weight: torch.Tensor) -> torch.Tensor:
    """PyTorch OIHW -> GMKNET OHWI (out, kh, kw, in)."""
    return weight.permute(0, 2, 3, 1).contiguous()


@torch.no_grad()
def collect_tensors(model: GomokuNet) -> list[tuple[str, torch.Tensor]]:
    tensors: list[tuple[str, torch.Tensor]] = []

    def add(name: str, tensor: torch.Tensor) -> None:
        tensor = tensor.detach().to(torch.float32).contiguous()
        if not torch.isfinite(tensor).all():
            raise ValueError(f"张量 {name} 含 NaN/Inf，拒绝导出")
        tensors.append((name, tensor))

    stem_conv, stem_bn = model.stem[0], model.stem[1]
    weight, bias = fuse_conv_bn(stem_conv.weight, stem_conv.bias, stem_bn)
    add("stem.weight", conv_to_ohwi(weight))
    add("stem.bias", bias)

    for index, block in enumerate(model.blocks):
        seq = block.residual_block
        for conv_index, bn_offset, suffix in ((0, 1, "conv1"), (3, 4, "conv2")):
            conv = seq[conv_index]
            bn = seq[bn_offset]
            weight, bias = fuse_conv_bn(conv.weight, conv.bias, bn)
            add(f"blocks.{index}.{suffix}.weight", conv_to_ohwi(weight))
            add(f"blocks.{index}.{suffix}.bias", bias)

    weight, bias = fuse_conv_bn(model.p_conv.weight, model.p_conv.bias, model.p_bn)
    add("policy.conv.weight", conv_to_ohwi(weight))
    add("policy.conv.bias", bias)
    add("policy.out.weight", conv_to_ohwi(model.p_out.weight))
    add("policy.out.bias", model.p_out.bias)

    weight, bias = fuse_conv_bn(model.v_conv.weight, model.v_conv.bias, model.v_bn)
    add("value.conv.weight", conv_to_ohwi(weight))
    add("value.conv.bias", bias)
    add("value.fc1.weight", model.v_fc1.weight)
    add("value.fc1.bias", model.v_fc1.bias)
    add("value.fc2.weight", model.v_fc2.weight)
    add("value.fc2.bias", model.v_fc2.bias)

    expected = 2 + 4 * N_BLOCKS + 4 + 6
    if len(tensors) != expected:
        raise AssertionError(f"内部错误：导出张量数 {len(tensors)} != {expected}")
    return tensors


def write_model(path: Path, tensors: list[tuple[str, torch.Tensor]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(MODEL_MAGIC)
        f.write(struct.pack(
            "<8I", MODEL_VERSION, MODEL_HEADER_SIZE, BOARD_SIZE, IN_CHANNELS,
            CHANNELS, N_BLOCKS, VALUE_HIDDEN, len(tensors),
        ))
        for name, tensor in tensors:
            name_bytes = name.encode("ascii")
            shape = list(tensor.shape)
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)
            f.write(struct.pack("<I", len(shape)))
            f.write(struct.pack(f"<{len(shape)}I", *shape))
            array = np.asarray(tensor.numpy(), dtype="<f4")
            f.write(struct.pack("<IQ", 0, array.nbytes))
            f.write(array.tobytes(order="C"))


# ---------------------------------------------------------------------------
# Reference vectors (verify the C++ runtime against PyTorch)
# ---------------------------------------------------------------------------
@dataclass
class Position:
    cells: np.ndarray
    player: int
    last: int


def make_position(moves: list[tuple[int, int]]) -> Position:
    cells = np.zeros((CELLS,), dtype=np.int8)
    player = 1
    last = -1
    for row, col in moves:
        action = row * BOARD_SIZE + col
        if cells[action] != 0:
            raise ValueError(f"重复落子: {(row, col)}")
        cells[action] = player
        last = action
        player = -player
    return Position(cells, player, last)


def encode_nhwc(position: Position) -> np.ndarray:
    result = np.zeros((CELLS, IN_CHANNELS), dtype=np.float32)
    result[:, 0] = (position.cells == position.player).astype(np.float32)
    result[:, 1] = (position.cells == -position.player).astype(np.float32)
    result[:, 2] = (position.cells == 0).astype(np.float32)
    if 0 <= position.last < CELLS:
        result[position.last, 3] = 1.0
    return result


def collect_positions() -> list[Position]:
    positions: list[Position] = []

    # Empty board.
    positions.append(make_position([]))

    # A few deterministic random positions of increasing length.
    rng = random.Random(20261220)
    for target in (1, 5, 12, 30, 70):
        cells = np.zeros((CELLS,), dtype=np.int8)
        player = 1
        last = -1
        for _ in range(target):
            legal = np.flatnonzero(cells == 0)
            if len(legal) == 0:
                break
            action = int(rng.choice(legal.tolist()))
            cells[action] = player
            last = action
            player = -player
            # Stop if the game is over; network evaluation is still valid.
            row, col = divmod(action, BOARD_SIZE)
            win = False
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                count = 1
                for sign in (-1, 1):
                    r, c = row + sign * dr, col + sign * dc
                    while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and \
                            cells[r * BOARD_SIZE + c] == cells[action]:
                        count += 1
                        r += sign * dr
                        c += sign * dc
                if count >= 5:
                    win = True
                    break
            if win:
                break
        positions.append(Position(cells, player, last))

    # Tactical positions from model.py's probe_value().
    win_cells = np.zeros((CELLS,), dtype=np.int8)
    for col in range(4, 8):
        win_cells[7 * BOARD_SIZE + col] = 1
    win_cells[8 * BOARD_SIZE + 8] = -1
    positions.append(Position(win_cells, 1, 8 * BOARD_SIZE + 8))

    loss_cells = np.zeros((CELLS,), dtype=np.int8)
    for col in range(4, 8):
        loss_cells[7 * BOARD_SIZE + col] = -1
    loss_cells[8 * BOARD_SIZE + 8] = 1
    positions.append(Position(loss_cells, 1, 7 * BOARD_SIZE + 7))

    # A white-to-move position with a diagonal threat.
    diag = make_position([
        (7, 7), (6, 6), (8, 8), (6, 8), (9, 9), (6, 7), (10, 10),
    ])
    positions.append(diag)

    return positions


@torch.no_grad()
def make_reference_vectors(model: GomokuNet, path: Path) -> int:
    positions = collect_positions()
    records: list[bytes] = []
    for position in positions:
        # The training encoder produces CHW; reorder it to the NHWC layout the
        # C++ runtime uses.  Both represent the same tensor.
        nhwc = encode_nhwc(position)
        nchw = nhwc.reshape(BOARD_SIZE, BOARD_SIZE, IN_CHANNELS).transpose(2, 0, 1)
        x = torch.from_numpy(np.ascontiguousarray(nchw)).unsqueeze(0)
        logits, value = model(x)
        logits = logits[0].cpu().numpy().astype("<f4")
        value_f = np.float32(value[0].item())
        header = struct.pack(
            "<225bbBh",
            *position.cells.tolist(),
            int(position.player),
            1 if position.last >= 0 else 0,
            int(position.last),
        )
        records.append(header + logits.tobytes() + struct.pack("<f", value_f))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(REFERENCE_MAGIC)
        f.write(struct.pack("<II", REFERENCE_VERSION, len(records)))
        for record in records:
            f.write(record)
    return len(records)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def find_default_checkpoint() -> Path:
    candidates = [
        ROOT / "gomoku_15x15_490.pt",
        ROOT / "model.pt",
        ROOT / "source_model.pt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "找不到模型文件，请用 --checkpoint 指定 .pt 路径。已查找："
        + ", ".join(c.name for c in candidates)
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="PyTorch .pt 文件（默认自动查找 gomoku_15x15_490.pt 等）")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "weights" / "Zuti-Gomoku1-easy-0.16m.gmk",
                        help="输出的 GMKNET1 权重文件")
    parser.add_argument("--reference", type=Path, default=ROOT / "tests" / "reference_vectors.bin",
                        help="输出的 PyTorch 参考向量（供 C++ selftest 使用）")
    parser.add_argument("--no-reference", action="store_true", help="不生成参考向量")
    args = parser.parse_args()

    checkpoint_path = args.checkpoint or find_default_checkpoint()
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_file():
        print(f"错误：找不到 checkpoint：{checkpoint_path}", file=sys.stderr)
        return 2

    torch.set_num_threads(1)
    print(f"checkpoint : {checkpoint_path}")
    print(f"sha256     : {sha256(checkpoint_path)}")

    model, _ = load_model(checkpoint_path)
    tensors = collect_tensors(model)
    write_model(args.output, tensors)

    parameter_count = sum(p.numel() for p in model.parameters())
    exported_weights = sum(tensor.numel() for _, tensor in tensors)
    print(f"训练参数量 : {parameter_count:,} ({parameter_count / 1e6:.4f} M)")
    print(f"推理权重数 : {exported_weights:,}（BatchNorm 折入卷积层后的 float 数量）")
    print(f"张量数     : {len(tensors)}")
    print(f"权重文件   : {args.output} ({args.output.stat().st_size:,} bytes)")

    if not args.no_reference:
        count = make_reference_vectors(model, args.reference)
        print(f"参考向量   : {args.reference} ({count} 个局面)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
