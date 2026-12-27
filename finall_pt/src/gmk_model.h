#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gmk {

// The network is fixed to a 15x15 board with 4 input planes (see Board::encode).
constexpr int kBoardSize = 15;
constexpr int kCells = kBoardSize * kBoardSize;

struct ConvWeights {
    int in = 0;
    int out = 0;
    int kernel = 1;
    std::vector<float> w;  // OHWI: [out][kernel][kernel][in]
    std::vector<float> b;  // [out]
};

struct LinearWeights {
    int in = 0;
    int out = 0;
    std::vector<float> w;  // [out][in]
    std::vector<float> b;  // [out]
};

struct ResidualBlockWeights {
    ConvWeights conv1;
    ConvWeights conv2;
};

struct ModelInfo {
    int boardSize = 0;
    int inChannels = 0;
    int channels = 0;
    int blocks = 0;
    int valueHidden = 0;
    int tensorCount = 0;
};

// CPU inference for the exported Gomoku network ("GMKNET1" file).
//
// Input layout: float[boardSize * boardSize][inChannels], i.e. NHWC with
// cell-major rows. Board::encode() produces exactly this layout.
// Output: 225 policy logits plus one value in [-1, 1].
//
// The weights are stored in inference-ready form (batch-norm folded into
// convolutions), so loading does not depend on PyTorch or on any DLL.
class Model {
public:
    bool load(const std::wstring& path, std::string& error);

    const ModelInfo& info() const { return info_; }
    // Number of float32 values stored in the model (weights + folded biases).
    std::size_t weightCount() const { return weightCount_; }

    void forward(const float* input, float* policyLogits, float& value) const;

private:
    void conv3x3(const float* in, float* out, const ConvWeights& cw, bool relu) const;
    void conv1x1(const float* in, float* out, const ConvWeights& cw, bool relu) const;
    void linear(const float* in, float* out, const LinearWeights& lw, bool relu) const;
    void gemm(const float* a, const float* weights, float* out, int m, int n, int k,
              const float* bias, bool relu) const;

    ModelInfo info_;
    std::size_t weightCount_ = 0;

    ConvWeights stem_;
    std::vector<ResidualBlockWeights> blocks_;
    ConvWeights policyConv_;
    ConvWeights policyOut_;
    ConvWeights valueConv_;
    LinearWeights valueFc1_;
    LinearWeights valueFc2_;

    // Scratch space reused by forward(). A Model is not thread-safe.
    mutable std::vector<float> a_;
    mutable std::vector<float> b_;
    mutable std::vector<float> c_;
    mutable std::vector<float> im2col_;
    mutable std::vector<float> policyMid_;
    mutable std::vector<float> valuePlane_;
    mutable std::vector<float> hidden_;
};

}  // namespace gmk
