// Small command-line front end for checking a position without the GUI.
//
//   gmk_infer <model.gmk> [row,col ...]
//
// Moves are listed in playing order, starting with black.

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "gmk_model.h"
#include "gomoku.h"

namespace {

bool parseMove(const std::wstring& text, int& action) {
    const size_t comma = text.find(L',');
    if (comma == std::wstring::npos || comma == 0 || comma + 1 >= text.size()) {
        return false;
    }
    try {
        size_t usedRow = 0;
        size_t usedCol = 0;
        const int row = std::stoi(text.substr(0, comma), &usedRow);
        const int col = std::stoi(text.substr(comma + 1), &usedCol);
        if (usedRow != comma || usedCol != text.size() - comma - 1) {
            return false;
        }
        if (row < 0 || row >= gmk::kBoardSize || col < 0 || col >= gmk::kBoardSize) {
            return false;
        }
        action = row * gmk::kBoardSize + col;
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
    if (argc < 2) {
        std::wcout << L"usage: gmk_infer <model.gmk> [row,col ...]\n";
        return 2;
    }

    std::string error;
    gmk::Model model;
    if (!model.load(argv[1], error)) {
        std::wcerr << L"model load failed: " << error.c_str() << L"\n";
        return 1;
    }

    gmk::Board board;
    for (int i = 2; i < argc; ++i) {
        int action = -1;
        if (!parseMove(argv[i], action)) {
            std::wcerr << L"invalid move: " << argv[i] << L" (expected row,col)\n";
            return 2;
        }
        if (!board.place(action)) {
            std::wcerr << L"illegal move: " << argv[i] << L"\n";
            return 2;
        }
    }

    if (board.terminal()) {
        const int winner = board.winnerAfterLast();
        std::cout << "game over: ";
        if (winner == 0) {
            std::cout << "draw\n";
        } else {
            std::cout << (winner > 0 ? "black wins\n" : "white wins\n");
        }
    }

    std::array<float, gmk::kCells> logits{};
    float value = 0.0f;
    const int best = gmk::chooseAiMove(model, board, logits.data(), value);
    const gmk::ModelInfo& info = model.info();
    std::cout << "model: 15x15, " << info.channels << " channels, " << info.blocks
              << " blocks, " << model.weightCount() << " weight elements\n";
    std::cout << "moves: " << board.moves() << ", next player: "
              << (board.player() > 0 ? "black" : "white") << "\n";
    std::cout << std::fixed << std::setprecision(5);
    std::cout << "value (for player to move): " << (value >= 0 ? "+" : "") << value << "\n";

    std::vector<std::pair<float, int>> legal;
    legal.reserve(gmk::kCells);
    double maxLogit = 0.0;
    bool haveLogit = false;
    for (int action = 0; action < gmk::kCells; ++action) {
        if (board.cell(action) == gmk::kEmpty) {
            legal.emplace_back(logits[action], action);
            if (!haveLogit || logits[action] > maxLogit) {
                maxLogit = logits[action];
                haveLogit = true;
            }
        }
    }
    std::sort(legal.begin(), legal.end(), [](const auto& lhs, const auto& rhs) {
        if (lhs.first != rhs.first) {
            return lhs.first > rhs.first;
        }
        return lhs.second < rhs.second;
    });

    double sumExp = 0.0;
    std::vector<double> expValues(legal.size());
    for (size_t i = 0; i < legal.size(); ++i) {
        expValues[i] = std::exp(static_cast<double>(legal[i].first) - maxLogit);
        sumExp += expValues[i];
    }

    if (best >= 0) {
        std::cout << "best move: (" << (best / gmk::kBoardSize) << ", "
                  << (best % gmk::kBoardSize) << ")\n";
    }
    std::cout << "top legal moves:\n";
    const size_t show = std::min<size_t>(legal.size(), 5);
    for (size_t i = 0; i < show; ++i) {
        const int action = legal[i].second;
        const double probability = expValues[i] / sumExp;
        std::cout << "  (" << (action / gmk::kBoardSize) << ", "
                  << (action % gmk::kBoardSize) << ")  logit=" << legal[i].first
                  << "  prob=" << std::setprecision(4) << probability << "\n";
    }
    return 0;
}
