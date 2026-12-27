#include "gomoku.h"

#include <limits>

namespace gmk {
namespace {

constexpr int kDirections[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};

}  // namespace

void Board::reset() {
    cells_.fill(kEmpty);
    player_ = kBlack;
    last_ = -1;
    moves_ = 0;
}

bool Board::occupied(int action) const {
    return action >= 0 && action < kCells && cells_[static_cast<size_t>(action)] != kEmpty;
}

bool Board::place(int action) {
    if (action < 0 || action >= kCells) {
        return false;
    }
    if (cells_[static_cast<size_t>(action)] != kEmpty) {
        return false;
    }
    cells_[static_cast<size_t>(action)] = static_cast<int8_t>(player_);
    last_ = action;
    ++moves_;
    player_ = -player_;
    return true;
}

int Board::winnerAfterLast() const {
    if (last_ < 0 || last_ >= kCells) {
        return 0;
    }
    const int startRow = last_ / kBoardSize;
    const int startCol = last_ % kBoardSize;
    const int stone = cells_[static_cast<size_t>(last_)];
    if (stone == kEmpty) {
        return 0;
    }

    for (const auto& direction : kDirections) {
        int count = 1;
        for (int sign = -1; sign <= 1; sign += 2) {
            int r = startRow + sign * direction[0];
            int c = startCol + sign * direction[1];
            while (r >= 0 && r < kBoardSize && c >= 0 && c < kBoardSize &&
                   cells_[static_cast<size_t>(r * kBoardSize + c)] == stone) {
                ++count;
                r += sign * direction[0];
                c += sign * direction[1];
            }
        }
        if (count >= 5) {
            return stone;
        }
    }
    return 0;
}

bool Board::terminal() const {
    return full() || winnerAfterLast() != 0;
}

void Board::encode(float* out) const {
    for (int action = 0; action < kCells; ++action) {
        const int8_t stone = cells_[static_cast<size_t>(action)];
        float* dst = out + static_cast<size_t>(action) * 4;
        dst[0] = stone == player_ ? 1.0f : 0.0f;
        dst[1] = stone == -player_ ? 1.0f : 0.0f;
        dst[2] = stone == kEmpty ? 1.0f : 0.0f;
        dst[3] = action == last_ ? 1.0f : 0.0f;
    }
}

void Board::setState(const std::array<int8_t, kCells>& cells, int player, int last) {
    cells_ = cells;
    player_ = player < 0 ? -1 : 1;
    last_ = (last >= 0 && last < kCells) ? last : -1;
    moves_ = 0;
    for (const int8_t stone : cells_) {
        if (stone != kEmpty) {
            ++moves_;
        }
    }
}

int chooseAiMove(const Model& model, const Board& board, float* logits, float& value) {
    float input[static_cast<size_t>(kCells) * 4];
    board.encode(input);
    model.forward(input, logits, value);

    int bestAction = -1;
    float bestLogit = -std::numeric_limits<float>::infinity();
    for (int action = 0; action < kCells; ++action) {
        if (board.cell(action) != kEmpty) {
            continue;
        }
        const float logit = logits[action];
        if (bestAction < 0 || logit > bestLogit) {
            bestAction = action;
            bestLogit = logit;
        }
    }
    return bestAction;
}

}  // namespace gmk
