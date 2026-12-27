import copy
import glob
import math
import os
import random
import re
from collections import deque
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(8)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===================== 配置 =====================
class Config:
    board_size = 15
    win_len = 5

    in_ch = 4
    channels = 32
    n_blocks = 8

    num_simulations = 200
    c_puct = 1.0
    temp_threshold = 15
    candidate_radius = 2
    dirichlet_eps = 0.25
    dirichlet_alpha_min = 0.03
    dirichlet_total = 10.0      # alpha = max(alpha_min, total / n) —— 随候选数缩放

    batch_size = 128
    buffer_size = 100000
    train_steps = 50

    games_per_iteration = 8
    rule_opponent_ratio = 0.5

    lr = 3e-4
    weight_decay = 1e-4
    grad_clip = 1.0
    use_amp = (device.type == 'cuda')
    save_every = 5
    eval_every = 5
    eval_games = 20
    eval_mcts_sims = 50
    # Batch leaf evaluations to reduce per-simulation GPU launch and sync overhead.
    mcts_batch_size = 8 if device.type == 'cuda' else 1

    max_checkpoints = 5
    ckpt_prefix = f'gomoku_{board_size}x{board_size}_'


# ===================== 网络 =====================
class ResidualBlock(nn.Module):
    def __init__(self, c):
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
    def __init__(self, in_ch=4, c=32, n_blocks=8, board_size=15):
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
        self.v_fc1 = nn.Linear(board_size * board_size, 64)
        self.v_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        B = x.size(0)
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        p = F.relu(self.p_bn(self.p_conv(h)), inplace=True)
        p = self.p_out(p).view(B, -1)
        v = F.relu(self.v_bn(self.v_conv(h)), inplace=True).view(B, -1)
        v = F.relu(self.v_fc1(v), inplace=True)
        v = torch.tanh(self.v_fc2(v)).view(B)
        return p, v


# ===================== 棋盘 =====================
class Board:
    def __init__(self, size=15, win_len=5):
        self.size = size
        self.win_len = win_len
        self.board = np.zeros((size, size), dtype=np.int8)
        self.player = 1
        self.last = None
        self.moves = 0

    def clone(self):
        b = Board.__new__(Board)
        b.size = self.size
        b.win_len = self.win_len
        b.board = self.board.copy()
        b.player = self.player
        b.last = self.last
        b.moves = self.moves
        return b

    def legal(self):
        return np.flatnonzero(self.board.reshape(-1) == 0)

    def _win_at(self, r, c):
        p = self.board[r, c]
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            cnt = 1
            for s in (1, -1):
                nr, nc = r + s * dr, c + s * dc
                while 0 <= nr < self.size and 0 <= nc < self.size and self.board[nr, nc] == p:
                    cnt += 1
                    nr += s * dr
                    nc += s * dc
            if cnt >= self.win_len:
                return True
        return False

    def terminal(self):
        if self.last is None:
            return False
        r, c = divmod(self.last, self.size)
        if self._win_at(r, c):
            return True
        return self.moves >= self.size * self.size

    def winner(self):
        if self.last is None:
            return 0
        r, c = divmod(self.last, self.size)
        return int(self.board[r, c]) if self._win_at(r, c) else 0

    def step(self, action):
        r, c = divmod(action, self.size)
        self.board[r, c] = self.player
        self.last = action
        self.moves += 1
        self.player = -self.player


def encode(board):
    s = board.size
    plane = np.zeros((4, s, s), dtype=np.float32)
    plane[0] = (board.board == board.player)
    plane[1] = (board.board == -board.player)
    plane[2] = (board.board == 0)
    if board.last is not None:
        r, c = divmod(board.last, s)
        plane[3, r, c] = 1.0
    return plane


# ===================== 候选点过滤（向量化） =====================
def get_candidates(board, radius=2):
    """已有棋子周围 radius 格内的空位。纯 numpy 向量化版本。"""
    s = board.size
    if board.moves == 0:
        c = s // 2
        return np.array([(c + dr) * s + (c + dc)
                         for dr in (-1, 0, 1) for dc in (-1, 0, 1)])
    occ = (board.board != 0).astype(np.int8)
    acc = np.zeros_like(occ)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            r_dst0 = max(0, dr);  r_dst1 = s + min(0, dr)
            c_dst0 = max(0, dc);  c_dst1 = s + min(0, dc)
            r_src0 = max(0, -dr); r_src1 = s + min(0, -dr)
            c_src0 = max(0, -dc); c_src1 = s + min(0, -dc)
            acc[r_dst0:r_dst1, c_dst0:c_dst1] |= occ[r_src0:r_src1, c_src0:c_src1]
    cand = (acc > 0) & (board.board == 0)
    return np.flatnonzero(cand.reshape(-1))


# ===================== 规则程序 =====================
def threat_score(count, open_ends):
    if count >= 5:  return 1_000_000
    if count == 4:
        if open_ends == 2: return 100_000
        if open_ends == 1: return 10_000
        return 0
    if count == 3:
        if open_ends == 2: return 5_000
        if open_ends == 1: return 500
        return 0
    if count == 2:
        if open_ends == 2: return 500
        if open_ends == 1: return 50
        return 0
    if count == 1:
        return 10 if open_ends == 2 else 1
    return 0


def has_neighbor(board, r, c, radius=2):
    s = board.size
    r0, r1 = max(0, r - radius), min(s, r + radius + 1)
    c0, c1 = max(0, c - radius), min(s, c + radius + 1)
    return bool(np.any(board.board[r0:r1, c0:c1] != 0))


def score_move(board, r, c, player):
    s = board.size
    board.board[r, c] = player
    score = 0
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        count = 1
        open_ends = 0
        nr, nc = r + dr, c + dc
        while 0 <= nr < s and 0 <= nc < s and board.board[nr, nc] == player:
            count += 1; nr += dr; nc += dc
        if 0 <= nr < s and 0 <= nc < s and board.board[nr, nc] == 0:
            open_ends += 1
        nr, nc = r - dr, c - dc
        while 0 <= nr < s and 0 <= nc < s and board.board[nr, nc] == player:
            count += 1; nr -= dr; nc -= dc
        if 0 <= nr < s and 0 <= nc < s and board.board[nr, nc] == 0:
            open_ends += 1
        score += threat_score(count, open_ends)
    board.board[r, c] = 0
    return score


def heuristic_move(board):
    s = board.size
    p = board.player
    best_score = -1
    best_moves = []
    # The rule player scores only empty cells near existing stones. Reuse the
    # vectorized candidate filter instead of checking every square separately.
    candidates = range(s * s) if board.moves == 0 else get_candidates(board, radius=2)
    for a in candidates:
        r, c = divmod(int(a), s)
        if board.board[r, c] != 0:
            continue
        attack = score_move(board, r, c, p)
        defend = score_move(board, r, c, -p)
        score = attack + defend * 0.9
        if score > best_score:
            best_score = score
            best_moves = [a]
        elif score == best_score:
            best_moves.append(a)
    if not best_moves:
        legal = board.legal()
        if len(legal) == 0:
            return None
        return int(np.random.choice(legal))
    return random.choice(best_moves)


# ===================== 战术先验（只扫 candidate） =====================
def immediate_win_or_block_mask(board, candidates=None):
    s = board.size
    if candidates is None:
        candidates = np.flatnonzero(board.board.reshape(-1) == 0)
    p = board.player
    opp = -p
    mask = np.zeros(s * s, dtype=bool)
    for a in candidates:
        a = int(a)
        r, c = divmod(a, s)
        if board.board[r, c] != 0:
            continue
        board.board[r, c] = p
        if board._win_at(r, c):
            mask[a] = True
            board.board[r, c] = 0
            continue
        board.board[r, c] = opp
        if board._win_at(r, c):
            mask[a] = True
        board.board[r, c] = 0
    return mask


# ===================== MCTS =====================
class Node:
    __slots__ = ('parent', 'children', 'P', 'N', 'W', 'player', 'action', 'expanded')

    def __init__(self, parent=None, action=None, player=None, prior=0.0):
        self.parent = parent
        self.children = {}
        self.P = prior
        self.N = 0
        self.W = 0.0
        self.player = player
        self.action = action
        self.expanded = False

    @property
    def Q(self):
        return self.W / self.N if self.N > 0 else 0.0


class MCTS:
    def __init__(self, net, cfg):
        self.net = net
        self.cfg = cfg

    @torch.inference_mode()
    def _eval_batch(self, boards):
        if not boards:
            return []
        states = np.stack([encode(board) for board in boards])
        x = torch.from_numpy(states).to(self.cfg.device)
        use_amp = bool(getattr(self.cfg, 'use_amp', False) and self.cfg.device.type == 'cuda')
        with torch.amp.autocast('cuda', enabled=use_amp):
            logits, values = self.net(x)
        # One host transfer avoids synchronizing separately for logits and values.
        output = torch.cat((logits.float(), values.float().unsqueeze(1)), dim=1).cpu().numpy()
        result = []
        for board, row in zip(boards, output):
            policy_logits = row[:-1]
            value = float(row[-1])
            cand = get_candidates(board, self.cfg.candidate_radius)
            mask = np.zeros(self.cfg.board_size * self.cfg.board_size, dtype=bool)
            mask[cand] = True
            policy_logits = np.where(mask, policy_logits, -1e9)
            if len(cand):
                policy_logits -= policy_logits.max()
                probs = np.exp(policy_logits)
                probs /= probs.sum() + 1e-12
            else:
                probs = np.zeros_like(policy_logits, dtype=np.float32)
            result.append((probs, value))
        return result

    def _eval(self, board):
        return self._eval_batch([board])[0]

    def _select(self, node, reserved_leaves=None, blocked_edges=None):
        best_score, best_a = -1e9, None
        total = sum(c.N for c in node.children.values())
        sqrt_total = math.sqrt(total + 1)
        for a, child in node.children.items():
            if reserved_leaves is not None and id(child) in reserved_leaves:
                continue
            if blocked_edges is not None and (id(node), a) in blocked_edges:
                continue
            score = -child.Q + self.cfg.c_puct * child.P * sqrt_total / (1 + child.N)
            if score > best_score:
                best_score, best_a = score, a
        return best_a

    def _expand(self, node, board, probs):
        for a in get_candidates(board, self.cfg.candidate_radius):
            a = int(a)
            child = Node(parent=node, action=a, player=-node.player, prior=float(probs[a]))
            node.children[a] = child
        node.expanded = True

    def search(self, board):
        root = Node(player=board.player)
        probs, _ = self._eval(board)

        cand = get_candidates(board, self.cfg.candidate_radius)
        urgent = immediate_win_or_block_mask(board, cand)

        # ---- 先 urgent 加权 ----
        if urgent.any():
            probs = probs.copy()
            probs[urgent] *= 5.0
            probs /= probs.sum() + 1e-12

        # ---- 再对非 urgent 候选加 Dirichlet（alpha 随 n 缩放） ----
        non_urgent_cand = cand[~urgent[cand]]
        n_nc = len(non_urgent_cand)
        if self.cfg.dirichlet_eps > 0 and n_nc > 0:
            alpha = max(self.cfg.dirichlet_alpha_min, self.cfg.dirichlet_total / n_nc)
            noise = np.random.dirichlet([alpha] * n_nc)
            probs = probs.copy()
            probs[non_urgent_cand] = (
                (1 - self.cfg.dirichlet_eps) * probs[non_urgent_cand]
                + self.cfg.dirichlet_eps * noise
            )
            probs /= probs.sum() + 1e-12

        self._expand(root, board, probs)

        batch_size = max(1, int(getattr(self.cfg, 'mcts_batch_size', 1)))
        completed = 0
        while completed < self.cfg.num_simulations:
            leaves = []
            terminal_paths = []
            reserved_leaves = set()
            blocked_edges = set()
            target = min(batch_size, self.cfg.num_simulations - completed)

            while len(leaves) + len(terminal_paths) < target:
                node = root
                sim = board.clone()
                path = [node]
                failed = False
                while node.expanded and node.children and not sim.terminal():
                    a = self._select(node, reserved_leaves, blocked_edges)
                    if a is None:
                        # This subtree is fully represented in the current batch.
                        if len(path) > 1:
                            blocked_edges.add((id(path[-2]), path[-1].action))
                            failed = True
                        break
                    node = node.children[a]
                    sim.step(a)
                    path.append(node)
                if failed:
                    continue
                if node is root and node.expanded and node.children and not sim.terminal() and \
                        self._select(node, reserved_leaves, blocked_edges) is None:
                    break
                if sim.terminal():
                    winner = sim.winner()
                    value = 0.0 if winner == 0 else -1.0
                    terminal_paths.append((path, value))
                else:
                    reserved_leaves.add(id(node))
                    leaves.append((node, sim, path))

            if not leaves and not terminal_paths:
                break

            if leaves:
                evaluations = self._eval_batch([sim for _, sim, _ in leaves])
                for (node, sim, path), (probs, value) in zip(leaves, evaluations):
                    self._expand(node, sim, probs)
                    v = value
                    for visited in reversed(path):
                        visited.N += 1
                        visited.W += v
                        v = -v

            for path, value in terminal_paths:
                v = value
                for visited in reversed(path):
                    visited.N += 1
                    visited.W += v
                    v = -v

            completed += len(leaves) + len(terminal_paths)

        visits = np.zeros(self.cfg.board_size * self.cfg.board_size, dtype=np.float32)
        for a, child in root.children.items():
            visits[a] = child.N
        return visits / (visits.sum() + 1e-8)


# ===================== 自博弈 =====================
def self_play(net, mcts, cfg):
    board = Board(cfg.board_size, cfg.win_len)
    states, pis, players = [], [], []
    while not board.terminal():
        probs = mcts.search(board)
        states.append(encode(board))
        pis.append(probs)
        players.append(board.player)
        if board.moves < cfg.temp_threshold:
            p = probs / (probs.sum() + 1e-12)
            a = int(np.random.choice(len(p), p=p))
        else:
            a = int(np.argmax(probs))
        board.step(a)
    w = board.winner()
    data = []
    for s, pi, pl in zip(states, pis, players):
        z = 0.0 if w == 0 else (1.0 if w == pl else -1.0)
        data.append((s, pi, z))
    return data


def play_vs_rule(net, mcts, cfg, model_player):
    """规则方 pi 全零：只贡献 value 信号，不参与 p_loss。"""
    board = Board(cfg.board_size, cfg.win_len)
    states, pis, players = [], [], []
    while not board.terminal():
        if board.player == model_player:
            probs = mcts.search(board)
            if board.moves < cfg.temp_threshold:
                p = probs / (probs.sum() + 1e-12)
                a = int(np.random.choice(len(p), p=p))
            else:
                a = int(np.argmax(probs))
        else:
            a = heuristic_move(board)
            if a is None:
                break

            probs = np.zeros(cfg.board_size * cfg.board_size, dtype=np.float32)
        states.append(encode(board))
        pis.append(probs)
        players.append(board.player)
        board.step(a)
    w = board.winner()
    data = []
    for s, pi, pl in zip(states, pis, players):
        z = 0.0 if w == 0 else (1.0 if w == pl else -1.0)
        data.append((s, pi, z))
    return data


# ===================== Buffer（list + 环形指针） =====================
class Buffer:
    def __init__(self, cap):
        self.cap = cap
        self.buf = []
        self.ptr = 0

    def add(self, data):
        for x in data:
            if len(self.buf) < self.cap:
                self.buf.append(x)
            else:
                self.buf[self.ptr] = x
                self.ptr = (self.ptr + 1) % self.cap

    def sample(self, n):
        L = len(self.buf)
        if L < n:
            return list(self.buf)
        if random.random() < 0.6:
            k = max(n, L // 5)
            if L < self.cap:
                pool = self.buf[-k:]
            else:
                start = (self.ptr - k) % self.cap
                if start < self.ptr:
                    pool = self.buf[start:self.ptr]
                else:
                    pool = self.buf[start:] + self.buf[:self.ptr]
            return random.sample(pool, n)
        return random.sample(self.buf, n)

    def __len__(self):
        return len(self.buf)


def augment(state, pi, z, size):
    k = random.randint(0, 7)
    rot, flip = k % 4, k // 4
    pi2 = pi.reshape(size, size)
    if rot:
        state = np.rot90(state, rot, axes=(1, 2)).copy()
        pi2 = np.rot90(pi2, rot).copy()
    if flip:
        state = np.flip(state, axis=1).copy()
        pi2 = np.flip(pi2, axis=0).copy()
    return state, pi2.reshape(-1), z


# ===================== 训练一步（pi 全零样本跳过 p_loss） =====================
def train_step(net, opt, scaler, batch, cfg):
    states = torch.from_numpy(np.stack([b[0] for b in batch])).to(cfg.device)
    pis = torch.from_numpy(np.stack([b[1] for b in batch])).to(cfg.device)
    zs = torch.tensor(np.array([b[2] for b in batch], dtype=np.float32), device=cfg.device)

    has_pi = (pis.sum(dim=1) > 0.5).float()
    n_pi = has_pi.sum().clamp(min=1.0)

    opt.zero_grad(set_to_none=True)
    ctx = torch.amp.autocast('cuda') if cfg.use_amp else nullcontext()
    with ctx:
        logits, values = net(states)
        log_probs = F.log_softmax(logits, dim=1)
        per_sample_p = -(pis * log_probs).sum(dim=1)
        p_loss = (per_sample_p * has_pi).sum() / n_pi
        v_loss = F.mse_loss(values, zs)
        loss = p_loss + v_loss

    if cfg.use_amp:
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
        opt.step()
    # Keep scalar metrics on device and let the outer loop synchronize once.
    return loss.detach(), p_loss.detach(), v_loss.detach()


# ===================== 评估 =====================
def _make_eval_cfg(cfg):
    ec = copy.copy(cfg)
    ec.num_simulations = cfg.eval_mcts_sims
    ec.dirichlet_eps = 0.0
    return ec


def evaluate_vs_random(net, cfg, n_games=20):
    net.eval()
    eval_cfg = _make_eval_cfg(cfg)
    mcts = MCTS(net, eval_cfg)
    wins = draws = losses = 0
    for _ in range(n_games):
        board = Board(cfg.board_size, cfg.win_len)
        model_player = random.choice([1, -1])
        while not board.terminal():
            if board.player == model_player:
                probs = mcts.search(board)
                a = int(np.argmax(probs))
            else:
                a = int(np.random.choice(board.legal()))
            board.step(a)
        w = board.winner()
        if w == model_player: wins += 1
        elif w == 0: draws += 1
        else: losses += 1
    return wins, draws, losses


def evaluate_vs_rule(net, cfg, n_games=10):
    net.eval()
    eval_cfg = _make_eval_cfg(cfg)
    mcts = MCTS(net, eval_cfg)
    wins = draws = losses = 0
    for i in range(n_games):
        model_player = 1 if i % 2 == 0 else -1
        board = Board(cfg.board_size, cfg.win_len)
        while not board.terminal():
            if board.player == model_player:
                probs = mcts.search(board)
                a = int(np.argmax(probs))
            else:
                a = heuristic_move(board)
                if a is None:
                    break
            board.step(a)
        w = board.winner()
        if w == model_player: wins += 1
        elif w == 0: draws += 1
        else: losses += 1
    return wins, draws, losses


def probe_value(net, cfg):
    """两个分布内局面：
    - b_win : 黑四连 (7,4)-(7,7) + 白 (8,8)，last=白(8,8)，轮到黑 → 黑可立即成五 → 期望 +1
    - b_loss: 白四连 (7,4)-(7,7) 活四 + 黑 (8,8)，last=白(7,7)，轮到黑 → 黑必败 → 期望 -1
    """
    s = cfg.board_size

    b_win = Board(s, cfg.win_len)
    for c in range(4, 8):
        b_win.board[7, c] = 1
    b_win.board[8, 8] = -1
    b_win.player = 1
    b_win.last = 8 * s + 8
    b_win.moves = 5

    b_loss = Board(s, cfg.win_len)
    for c in range(4, 8):
        b_loss.board[7, c] = -1
    b_loss.board[8, 8] = 1
    b_loss.player = 1
    b_loss.last = 7 * s + 7
    b_loss.moves = 5

    was_training = net.training
    net.eval()
    try:
        with torch.no_grad():
            v_win = net(torch.from_numpy(encode(b_win)).unsqueeze(0).to(cfg.device))[1].item()
            v_loss = net(torch.from_numpy(encode(b_loss)).unsqueeze(0).to(cfg.device))[1].item()
    finally:
        if was_training:
            net.train()
    print(f"  probe: 当前方可立即成五 v={v_win:+.2f} (期望→+1) | 对方活四必败 v={v_loss:+.2f} (期望→-1)")


# ===================== 断点管理 =====================
def find_latest_checkpoint(prefix):
    files = glob.glob(f'{prefix}*.pt')
    if not files:
        return None, 0
    pattern = re.compile(rf'^{re.escape(prefix)}(\d+)\.pt$')
    versioned = []
    for f in files:
        m = pattern.match(os.path.basename(f))
        if m:
            versioned.append((int(m.group(1)), f))
    if not versioned:
        return None, 0
    versioned.sort(reverse=True)
    return versioned[0][1], versioned[0][0]


def cleanup_old_checkpoints(prefix, keep=5):
    files = glob.glob(f'{prefix}*.pt')
    pattern = re.compile(rf'^{re.escape(prefix)}(\d+)\.pt$')
    versioned = []
    for f in files:
        m = pattern.match(os.path.basename(f))
        if m:
            versioned.append((int(m.group(1)), f))
    versioned.sort(reverse=True)
    removed = 0
    for _, f in versioned[keep:]:
        try:
            os.remove(f); removed += 1
        except Exception as e:
            print(f'  failed to remove {f}: {e}')
    if removed > 0:
        print(f'  cleaned {removed} old checkpoint(s), kept {min(len(versioned), keep)}')


# ===================== 主循环 =====================
def main():
    torch.manual_seed(42); np.random.seed(42); random.seed(42)

    cfg = Config()
    cfg.device = device

    net = GomokuNet(
        in_ch=cfg.in_ch, c=cfg.channels,
        n_blocks=cfg.n_blocks, board_size=cfg.board_size
    ).to(cfg.device)

    opt = torch.optim.Adam(
        net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
        foreach=(cfg.device.type == 'cuda'),
    )
    scaler = torch.amp.GradScaler('cuda') if cfg.use_amp else None

    start_iter = 0
    ckpt_path, latest_iter = find_latest_checkpoint(cfg.ckpt_prefix)
    if ckpt_path is not None:
        print(f"resuming from {ckpt_path} (iter {latest_iter})")
        ckpt = torch.load(ckpt_path, map_location=cfg.device)
        net.load_state_dict(ckpt['model'])
        if 'optimizer' in ckpt:
            opt.load_state_dict(ckpt['optimizer'])
        if scaler is not None and ckpt.get('scaler') is not None:
            scaler.load_state_dict(ckpt['scaler'])
        for pg in opt.param_groups:
            pg['lr'] = cfg.lr
        print(f"  reset lr to {cfg.lr:.2e}")
        start_iter = latest_iter
        print(f"  resumed at iter {start_iter}")
    else:
        print("no checkpoint found, fresh start")

    buf = Buffer(cfg.buffer_size)
    mcts = MCTS(net, cfg)

    it = start_iter
    while True:
        # ---- 混合自博弈 ----
        net.eval()
        new_data = []
        for _ in range(cfg.games_per_iteration):
            if random.random() < cfg.rule_opponent_ratio:
                model_player = random.choice([1, -1])
                new_data.extend(play_vs_rule(net, mcts, cfg, model_player))
            else:
                new_data.extend(self_play(net, mcts, cfg))
        buf.add(new_data)

        # ---- 训练 ----
        net.train()
        total_loss = total_p = total_v = None
        n_steps = cfg.train_steps if len(buf) >= cfg.batch_size else 0
        for _ in range(n_steps):
            batch = buf.sample(cfg.batch_size)
            batch = [augment(s, pi, z, cfg.board_size) for s, pi, z in batch]
            l, pl, vl = train_step(net, opt, scaler, batch, cfg)
            if total_loss is None:
                total_loss, total_p, total_v = l.clone(), pl.clone(), vl.clone()
            else:
                total_loss += l; total_p += pl; total_v += vl

        if n_steps:
            avg_loss, avg_p, avg_v = (
                metric.item() / n_steps for metric in (total_loss, total_p, total_v)
            )
        else:
            avg_loss = avg_p = avg_v = 0.0
        lr_now = opt.param_groups[0]['lr']

        print(f"[iter {it:3d}] new={len(new_data):5d} buf={len(buf):6d} "
              f"loss={avg_loss:.4f} (p={avg_p:.4f} v={avg_v:.4f}) lr={lr_now:.2e}")

        # ---- 评估 ----
        if (it + 1) % cfg.eval_every == 0:
            w, d, l = evaluate_vs_random(net, cfg, cfg.eval_games)
            print(f"  eval vs random: W{w} D{d} L{l}")
            rw, rd, rl = evaluate_vs_rule(net, cfg, 10)
            print(f"  eval vs rule:   W{rw} D{rd} L{rl}")
            probe_value(net, cfg)

        # ---- 保存 + 清理 ----
        if (it + 1) % cfg.save_every == 0:
            ckpt = {
                'model': net.state_dict(),
                'optimizer': opt.state_dict(),
                'scaler': scaler.state_dict() if scaler is not None else None,
                'iter': it + 1,
            }
            path = f'{cfg.ckpt_prefix}{it+1}.pt'
            tmp_path = path + '.tmp'
            torch.save(ckpt, tmp_path)
            os.replace(tmp_path, path)
            print(f"  saved -> {path}")
            cleanup_old_checkpoints(cfg.ckpt_prefix, keep=cfg.max_checkpoints)

        it += 1


if __name__ == "__main__":
    main()