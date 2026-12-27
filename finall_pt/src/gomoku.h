#pragma once

#include <array>
#include <cstdint>

#include "gmk_model.h"

namespace gmk {

constexpr int8_t kEmpty = 0;
constexpr int8_t kBlack = 1;
constexpr int8_t kWhite = -1;

// Standard freestyle Gomoku: five or more in a row wins.
class Board {
public:
    Board() { reset(); }

    void reset();
    bool occupied(int action) const;
    bool place(int action);

    int moves() const { return moves_; }
    int player() const { return player_; }
    int last() const { return last_; }
    bool full() const { return moves_ >= kCells; }
    int cell(int action) const { return cells_[static_cast<size_t>(action)]; }
    const std::array<int8_t, kCells>& cells() const { return cells_; }

    int winnerAfterLast() const;
    bool terminal() const;

    // Produces the NHWC tensor expected by Model::forward().
    void encode(float* out) const;

    // Intended for tests and for loading saved positions.
    void setState(const std::array<int8_t, kCells>& cells, int player, int last);

private:
    std::array<int8_t, kCells> cells_{};
    int player_ = kBlack;
    int last_ = -1;
    int moves_ = 0;
};

// Picks the empty intersection with the largest policy logit. Returns -1 when
// the board is full. "logits" receives the raw 225 network outputs.
int chooseAiMove(const Model& model, const Board& board, float* logits, float& value);

}  // namespace gmk
