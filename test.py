# gui_demo.py
import numpy as np
import torch
import tkinter as tk
from model import GomokuNet, Board, encode, device

SIZE   = 15
CELL   = 38
MARGIN = 28
WIDTH  = 2 * MARGIN + (SIZE - 1) * CELL
RAD    = 15
DELAY  = 200  # AI 落子间隔 (ms)


class GomokuGUI:
    def __init__(self, root):
        self.root = root
        self.gen = 0                      # 用于废弃过期的 after 回调

        self.net = GomokuNet(board_size=SIZE).to(device)
        ckpt = torch.load('gomoku_15x15_3030.pt', map_location=device)
        self.net.load_state_dict(ckpt['model'])
        self.net.eval()

        self.canvas = tk.Canvas(root, width=WIDTH, height=WIDTH,
                                bg='#E8C888', highlightthickness=0)
        self.canvas.pack(padx=10, pady=(10, 5))
        self.canvas.bind('<Button-1>', self.on_click)

        bar = tk.Frame(root)
        bar.pack(pady=5)
        tk.Button(bar, text='重置 / 人类执黑', width=18,
                  command=lambda: self.start_human(1)).pack(side=tk.LEFT, padx=3)
        tk.Button(bar, text='重置 / 人类执白', width=18,
                  command=lambda: self.start_human(-1)).pack(side=tk.LEFT, padx=3)
        tk.Button(bar, text='AI vs AI 对弈', width=18,
                  command=self.start_ai_vs_ai).pack(side=tk.LEFT, padx=3)

        self.status = tk.Label(root, text='', font=('Arial', 12, 'bold'))
        self.status.pack(pady=(2, 0))
        self.value_label = tk.Label(root, text='', font=('Arial', 10), fg='#555')
        self.value_label.pack(pady=(0, 8))

        self.start_human(1)

    # ---------- 对局控制 ----------
    def start_human(self, human):
        self.gen += 1
        self.mode = 'human'
        self.human = human
        self.board = Board(SIZE, 5)
        self.last_move = None
        self.draw_board()
        self.update_status()
        self.value_label.config(text='')
        if self.board.player != human:      # AI 先手
            g = self.gen
            self.root.after(300, lambda g=g: self.ai_turn(g))

    def start_ai_vs_ai(self):
        self.gen += 1
        self.mode = 'ai_vs_ai'
        self.human = None
        self.board = Board(SIZE, 5)
        self.last_move = None
        self.draw_board()
        self.update_status()
        self.value_label.config(text='')
        g = self.gen
        self.root.after(300, lambda g=g: self.ai_turn(g))

    # ---------- 交互 ----------
    def on_click(self, event):
        if self.mode != 'human' or self.board.terminal():
            return
        if self.board.player != self.human:
            return
        c = round((event.x - MARGIN) / CELL)
        r = round((event.y - MARGIN) / CELL)
        if not (0 <= r < SIZE and 0 <= c < SIZE):
            return
        if self.board.board[r, c] != 0:
            return

        a = r * SIZE + c
        self.board.step(a)
        self.last_move = a
        self.draw_board()
        self.update_status()
        if self.board.terminal():
            return
        g = self.gen
        self.root.after(100, lambda g=g: self.ai_turn(g))

    # ---------- AI 一步 ----------
    def ai_turn(self, gen):
        if gen != self.gen:                 # 被重置/模式切换，丢弃
            return
        if self.board.terminal():
            self.update_status()
            return
        if self.mode == 'human' and self.board.player == self.human:
            return                          # 轮到人类
        a, v = self.ai_move()
        self.board.step(a)
        self.last_move = a
        self.draw_board()
        self.update_status()
        self.value_label.config(text=f'AI 上一步估值: {v:+.2f}')
        if self.board.terminal():
            return
        self.root.after(DELAY, lambda g=gen: self.ai_turn(g))

    def ai_move(self):
        x = torch.from_numpy(encode(self.board)).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, val = self.net(x)
        logits = logits[0].cpu().numpy()
        legal = self.board.board.reshape(-1) == 0
        logits = np.where(legal, logits, -1e9)
        a = int(np.argmax(logits))
        return a, float(val.item())

    # ---------- 状态 ----------
    def update_status(self):
        if self.board.terminal():
            w = self.board.winner()
            if w == 0:
                txt = '平局'
            elif self.mode == 'human':
                txt = '🎉 你赢了！' if w == self.human else '💻 AI 赢了！'
            else:
                txt = '黑棋获胜' if w == 1 else '白棋获胜'
            self.status.config(text=txt)
            return

        turn = '黑' if self.board.player == 1 else '白'
        if self.mode == 'human':
            if self.board.player == self.human:
                self.status.config(text=f'你的回合 ({turn})')
            else:
                self.status.config(text=f'AI 思考中… ({turn})')
        else:
            self.status.config(text=f'AI vs AI — {turn}方走棋')

    # ---------- 绘制 ----------
    def draw_board(self):
        cv = self.canvas
        cv.delete('all')

        # 网格
        for i in range(SIZE):
            p = MARGIN + i * CELL
            cv.create_line(p, MARGIN, p, MARGIN + (SIZE - 1) * CELL, fill='#3a2a1a')
            cv.create_line(MARGIN, p, MARGIN + (SIZE - 1) * CELL, p, fill='#3a2a1a')

        # 星位
        for r, c in [(3, 3), (3, 11), (11, 3), (11, 11), (7, 7)]:
            x = MARGIN + c * CELL
            y = MARGIN + r * CELL
            cv.create_oval(x - 3, y - 3, x + 3, y + 3, fill='#3a2a1a', outline='')

        # 坐标
        for i in range(SIZE):
            cv.create_text(MARGIN + i * CELL, MARGIN - 14, text=str(i),
                           font=('Arial', 8), fill='#3a2a1a')
            cv.create_text(MARGIN - 14, MARGIN + i * CELL, text=str(i),
                           font=('Arial', 8), fill='#3a2a1a')

        # 棋子
        for r in range(SIZE):
            for c in range(SIZE):
                v = self.board.board[r, c]
                if v == 0:
                    continue
                x = MARGIN + c * CELL
                y = MARGIN + r * CELL
                if v == 1:
                    fill, outline = '#111', '#000'
                else:
                    fill, outline = '#fafafa', '#333'
                cv.create_oval(x - RAD, y - RAD, x + RAD, y + RAD,
                               fill=fill, outline=outline, width=1.5)

        # 高亮最后一步
        if self.last_move is not None:
            r, c = divmod(self.last_move, SIZE)
            x = MARGIN + c * CELL
            y = MARGIN + r * CELL
            cv.create_oval(x - RAD - 2, y - RAD - 2, x + RAD + 2, y + RAD + 2,
                           outline='#e33', width=2.5)


def main():
    root = tk.Tk()
    root.title('五子棋 AI 演示 (15×15)')
    root.resizable(False, False)
    GomokuGUI(root)
    root.mainloop()


if __name__ == '__main__':
    main()