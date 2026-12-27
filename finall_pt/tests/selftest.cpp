// Self-test for the CPU runtime: compares C++ inference with PyTorch reference
// vectors and checks the board rules.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "gmk_model.h"
#include "gomoku.h"

namespace {

constexpr char kReferenceMagic[8] = {'G', 'M', 'K', 'V', 'E', 'C', '1', '\0'};
constexpr uint32_t kReferenceVersion = 1;
constexpr size_t kRecordSize = 225 + 4 + 225 * 4 + 4;

struct ReferenceCase {
    std::array<int8_t, gmk::kCells> cells{};
    int player = 1;
    int last = -1;
    std::array<float, gmk::kCells> logits{};
    float value = 0.0f;
};

bool readReferenceFile(const wchar_t* path, std::vector<ReferenceCase>& cases, std::string& error) {
    FILE* fp = _wfopen(path, L"rb");
    if (fp == nullptr) {
        error = "cannot open reference vector file";
        return false;
    }
    if (_fseeki64(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        error = "cannot seek reference vector file";
        return false;
    }
    const long long size = _ftelli64(fp);
    if (size < 16 || _fseeki64(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        error = "reference vector file is too small";
        return false;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(size));
    const size_t got = std::fread(raw.data(), 1, raw.size(), fp);
    fclose(fp);
    if (got != raw.size()) {
        error = "failed to read reference vector file";
        return false;
    }
    if (std::memcmp(raw.data(), kReferenceMagic, sizeof(kReferenceMagic)) != 0) {
        error = "bad reference vector magic";
        return false;
    }
    uint32_t version = 0;
    uint32_t count = 0;
    std::memcpy(&version, raw.data() + 8, 4);
    std::memcpy(&count, raw.data() + 12, 4);
    if (version != kReferenceVersion) {
        error = "unsupported reference vector version";
        return false;
    }
    if (count > 1000 || raw.size() != 16 + static_cast<size_t>(count) * kRecordSize) {
        error = "reference vector file has an unexpected size";
        return false;
    }
    cases.clear();
    cases.reserve(count);
    const uint8_t* ptr = raw.data() + 16;
    for (uint32_t i = 0; i < count; ++i, ptr += kRecordSize) {
        ReferenceCase c;
        std::memcpy(c.cells.data(), ptr, 225);
        c.player = static_cast<int8_t>(ptr[225]);
        const uint8_t hasLast = ptr[226];
        int16_t last = 0;
        std::memcpy(&last, ptr + 227, 2);
        c.last = hasLast ? static_cast<int>(last) : -1;
        std::memcpy(c.logits.data(), ptr + 229, 225 * 4);
        std::memcpy(&c.value, ptr + 229 + 900, 4);
        cases.push_back(c);
    }
    return true;
}

std::array<int8_t, gmk::kCells> makeCells(
    std::initializer_list<std::pair<int, int>> black,
    std::initializer_list<std::pair<int, int>> white) {
    std::array<int8_t, gmk::kCells> cells{};
    cells.fill(gmk::kEmpty);
    for (const auto& p : black) {
        cells[static_cast<size_t>(p.first * gmk::kBoardSize + p.second)] = gmk::kBlack;
    }
    for (const auto& p : white) {
        cells[static_cast<size_t>(p.first * gmk::kBoardSize + p.second)] = gmk::kWhite;
    }
    return cells;
}

int winnerFor(const std::array<int8_t, gmk::kCells>& cells, int last, int expectedPlayer) {
    gmk::Board board;
    board.setState(cells, expectedPlayer, last);
    return board.winnerAfterLast();
}

bool checkRules(std::string& error) {
    auto row = [](int r, int c0, int c1) {
        return [r, c0, c1](int8_t color) {
            std::array<int8_t, gmk::kCells> cells{};
            cells.fill(gmk::kEmpty);
            for (int c = c0; c <= c1; ++c) {
                cells[static_cast<size_t>(r * gmk::kBoardSize + c)] = color;
            }
            return cells;
        };
    };

    {
        const auto cells = row(7, 4, 8)(gmk::kBlack);
        if (winnerFor(cells, 7 * gmk::kBoardSize + 8, gmk::kBlack) != gmk::kBlack) {
            error = "horizontal five was not detected";
            return false;
        }
    }
    {
        const auto cells = row(7, 4, 7)(gmk::kWhite);
        if (winnerFor(cells, 7 * gmk::kBoardSize + 7, gmk::kWhite) != 0) {
            error = "four stones were wrongly treated as a win";
            return false;
        }
    }
    {
        const auto cells = row(7, 4, 9)(gmk::kBlack);
        if (winnerFor(cells, 7 * gmk::kBoardSize + 8, gmk::kBlack) != gmk::kBlack) {
            error = "overline was not detected";
            return false;
        }
    }
    {
        const auto cells = makeCells({{1, 4}, {2, 4}, {3, 4}, {4, 4}, {5, 4}}, {});
        if (winnerFor(cells, 5 * gmk::kBoardSize + 4, gmk::kBlack) != gmk::kBlack) {
            error = "vertical five was not detected";
            return false;
        }
    }
    {
        const auto cells = makeCells({{2, 3}, {3, 4}, {4, 5}, {5, 6}, {6, 7}}, {});
        if (winnerFor(cells, 6 * gmk::kBoardSize + 7, gmk::kBlack) != gmk::kBlack) {
            error = "diagonal five was not detected";
            return false;
        }
    }
    {
        const auto cells = makeCells({{2, 7}, {3, 6}, {4, 5}, {5, 4}, {6, 3}}, {});
        if (winnerFor(cells, 6 * gmk::kBoardSize + 3, gmk::kBlack) != gmk::kBlack) {
            error = "anti-diagonal five was not detected";
            return false;
        }
    }
    {
        gmk::Board board;
        if (!board.place(7 * gmk::kBoardSize + 7) || board.player() != gmk::kWhite ||
            board.last() != 7 * gmk::kBoardSize + 7 || board.moves() != 1) {
            error = "place() did not update the board state";
            return false;
        }
        if (board.place(7 * gmk::kBoardSize + 7)) {
            error = "place() accepted an occupied intersection";
            return false;
        }
        if (board.place(-1) || board.place(gmk::kCells)) {
            error = "place() accepted an out-of-range move";
            return false;
        }
    }
    {
        // A 2-wide brick pattern with no run of five in any direction.
        std::array<int8_t, gmk::kCells> full{};
        for (int r = 0; r < gmk::kBoardSize; ++r) {
            for (int c = 0; c < gmk::kBoardSize; ++c) {
                full[static_cast<size_t>(r * gmk::kBoardSize + c)] =
                    ((r + c / 2) % 2 == 0) ? gmk::kBlack : gmk::kWhite;
            }
        }
        gmk::Board board;
        board.setState(full, gmk::kBlack, gmk::kCells - 1);
        if (!board.full() || !board.terminal() || board.winnerAfterLast() != 0) {
            error = "a full board without five in a row should be a draw";
            return false;
        }
    }
    return true;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
    if (argc < 3) {
        std::cout << "usage: gmk_selftest <model.gmk> <reference_vectors.bin>\n";
        return 2;
    }

    std::string error;
    if (!checkRules(error)) {
        std::cout << "rule test FAILED: " << error << "\n";
        return 1;
    }
    std::cout << "rule tests: PASS\n";

    gmk::Model model;
    if (!model.load(argv[1], error)) {
        std::cout << "model load FAILED: " << error << "\n";
        return 1;
    }
    const gmk::ModelInfo& info = model.info();
    std::cout << "model: board=" << info.boardSize << " channels=" << info.channels
              << " blocks=" << info.blocks << " tensors=" << info.tensorCount
              << " weights=" << model.weightCount() << "\n";

    std::vector<ReferenceCase> cases;
    if (!readReferenceFile(argv[2], cases, error)) {
        std::cout << "reference load FAILED: " << error << "\n";
        return 1;
    }
    if (cases.empty()) {
        std::cout << "reference file has no cases\n";
        return 1;
    }

    float worstPolicy = 0.0f;
    float worstValue = 0.0f;
    int topMismatches = 0;
    int aiMismatches = 0;

    for (size_t index = 0; index < cases.size(); ++index) {
        const ReferenceCase& expected = cases[index];
        gmk::Board board;
        board.setState(expected.cells, expected.player, expected.last);
        float input[gmk::kCells * 4];
        board.encode(input);
        std::array<float, gmk::kCells> actual{};
        float value = 0.0f;
        model.forward(input, actual.data(), value);

        float policyError = 0.0f;
        int referenceTop = -1;
        int actualTop = -1;
        float referenceBest = -std::numeric_limits<float>::infinity();
        float actualBest = -std::numeric_limits<float>::infinity();
        for (int action = 0; action < gmk::kCells; ++action) {
            policyError = std::max(policyError, std::fabs(actual[action] - expected.logits[action]));
            if (expected.cells[static_cast<size_t>(action)] == gmk::kEmpty) {
                if (referenceTop < 0 || expected.logits[action] > referenceBest) {
                    referenceTop = action;
                    referenceBest = expected.logits[action];
                }
                if (actualTop < 0 || actual[action] > actualBest) {
                    actualTop = action;
                    actualBest = actual[action];
                }
            }
        }
        const float valueError = std::fabs(value - expected.value);
        if (referenceTop != actualTop) {
            ++topMismatches;
        }
        worstPolicy = std::max(worstPolicy, policyError);
        worstValue = std::max(worstValue, valueError);
        std::cout << "  case " << index << ": policy_err=" << policyError
                  << " value=" << value << " (err=" << valueError
                  << ") best_legal=" << actualTop << "\n";
    }

    // Also exercise the same top-move selection used by the GUI.
    for (size_t index = 0; index < cases.size(); ++index) {
        const ReferenceCase& expected = cases[index];
        gmk::Board board;
        board.setState(expected.cells, expected.player, expected.last);
        std::array<float, gmk::kCells> raw{};
        float value = 0.0f;
        const int action = gmk::chooseAiMove(model, board, raw.data(), value);
        int referenceTop = -1;
        float referenceBest = -std::numeric_limits<float>::infinity();
        for (int a = 0; a < gmk::kCells; ++a) {
            if (expected.cells[static_cast<size_t>(a)] == gmk::kEmpty &&
                (referenceTop < 0 || expected.logits[a] > referenceBest)) {
                referenceTop = a;
                referenceBest = expected.logits[a];
            }
        }
        if (action != referenceTop) {
            ++aiMismatches;
        }
    }

    const float policyTolerance = 5e-4f;
    const float valueTolerance = 5e-4f;
    const bool passed = worstPolicy <= policyTolerance && worstValue <= valueTolerance &&
                        topMismatches == 0 && aiMismatches == 0;
    std::cout << "worst policy error: " << worstPolicy << " (limit " << policyTolerance << ")\n";
    std::cout << "worst value error : " << worstValue << " (limit " << valueTolerance << ")\n";
    std::cout << "top-move mismatches: " << topMismatches << ", AI mismatches: " << aiMismatches << "\n";
    std::cout << (passed ? "ALL TESTS PASSED\n" : "TESTS FAILED\n");
    return passed ? 0 : 1;
}
