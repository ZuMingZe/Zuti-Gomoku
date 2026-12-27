#include "gmk_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <utility>

namespace gmk {
namespace {

constexpr char kMagic[8] = {'G', 'M', 'K', 'N', 'E', 'T', '1', '\0'};
constexpr uint32_t kVersion = 1;
constexpr uint32_t kHeaderSize = 40;
constexpr uint64_t kMaxFileSize = 64ull * 1024ull * 1024ull;
constexpr uint64_t kMaxTensorElements = 16ull * 1024ull * 1024ull;

struct Tensor {
    std::vector<uint32_t> shape;
    std::vector<float> data;
};

using TensorMap = std::unordered_map<std::string, Tensor>;

class ByteReader {
public:
    explicit ByteReader(const std::vector<uint8_t>& bytes) : bytes_(bytes) {}

    bool u32(uint32_t& value) {
        if (remaining() < 4) {
            return false;
        }
        value = static_cast<uint32_t>(bytes_[pos_]) |
                (static_cast<uint32_t>(bytes_[pos_ + 1]) << 8) |
                (static_cast<uint32_t>(bytes_[pos_ + 2]) << 16) |
                (static_cast<uint32_t>(bytes_[pos_ + 3]) << 24);
        pos_ += 4;
        return true;
    }

    bool u64(uint64_t& value) {
        if (remaining() < 8) {
            return false;
        }
        value = 0;
        for (int i = 0; i < 8; ++i) {
            value |= static_cast<uint64_t>(bytes_[pos_ + static_cast<size_t>(i)]) << (8 * i);
        }
        pos_ += 8;
        return true;
    }

    bool read(void* dst, size_t count) {
        if (count > remaining()) {
            return false;
        }
        if (count > 0) {
            std::memcpy(dst, bytes_.data() + pos_, count);
        }
        pos_ += count;
        return true;
    }

    bool skip(size_t count) {
        if (count > remaining()) {
            return false;
        }
        pos_ += count;
        return true;
    }

    size_t remaining() const { return bytes_.size() - pos_; }

private:
    const std::vector<uint8_t>& bytes_;
    size_t pos_ = 0;
};

std::string shapeToString(const std::vector<uint32_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            s += ',';
        }
        s += std::to_string(shape[i]);
    }
    s += ']';
    return s;
}

bool takeTensor(TensorMap& tensors, const std::string& name,
                std::initializer_list<uint32_t> expectedShape,
                std::vector<float>& out, std::string& error) {
    const auto it = tensors.find(name);
    if (it == tensors.end()) {
        error = "missing tensor: " + name;
        return false;
    }
    const std::vector<uint32_t> expected(expectedShape);
    if (it->second.shape != expected) {
        error = "unexpected shape for tensor '" + name + "': got " +
                shapeToString(it->second.shape) + ", expected " + shapeToString(expected);
        return false;
    }
    out = std::move(it->second.data);
    tensors.erase(it);
    return true;
}

bool loadConv(TensorMap& tensors, const std::string& prefix, int in, int out, int kernel,
              ConvWeights& conv, std::string& error) {
    conv.in = in;
    conv.out = out;
    conv.kernel = kernel;
    const uint32_t uIn = static_cast<uint32_t>(in);
    const uint32_t uOut = static_cast<uint32_t>(out);
    const uint32_t uKernel = static_cast<uint32_t>(kernel);
    if (!takeTensor(tensors, prefix + ".weight",
                    {uOut, uKernel, uKernel, uIn}, conv.w, error)) {
        return false;
    }
    return takeTensor(tensors, prefix + ".bias", {uOut}, conv.b, error);
}

bool loadLinear(TensorMap& tensors, const std::string& prefix, int in, int out,
                LinearWeights& linear, std::string& error) {
    linear.in = in;
    linear.out = out;
    if (!takeTensor(tensors, prefix + ".weight",
                    {static_cast<uint32_t>(out), static_cast<uint32_t>(in)},
                    linear.w, error)) {
        return false;
    }
    return takeTensor(tensors, prefix + ".bias", {static_cast<uint32_t>(out)},
                      linear.b, error);
}

bool readModelFile(const std::wstring& path, std::vector<uint8_t>& raw, std::string& error) {
    FILE* fp = _wfopen(path.c_str(), L"rb");
    if (fp == nullptr) {
        error = "cannot open model file";
        return false;
    }
    if (_fseeki64(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        error = "cannot seek model file";
        return false;
    }
    const long long size = _ftelli64(fp);
    if (size <= 0) {
        fclose(fp);
        error = "model file is empty or unreadable";
        return false;
    }
    if (static_cast<uint64_t>(size) > kMaxFileSize) {
        fclose(fp);
        error = "model file is too large";
        return false;
    }
    if (_fseeki64(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        error = "cannot seek model file";
        return false;
    }
    raw.resize(static_cast<size_t>(size));
    const size_t got = std::fread(raw.data(), 1, raw.size(), fp);
    fclose(fp);
    if (got != raw.size()) {
        error = "failed to read model file";
        return false;
    }
    return true;
}

}  // namespace

bool Model::load(const std::wstring& path, std::string& error) {
    error.clear();
    info_ = ModelInfo{};
    weightCount_ = 0;
    stem_ = ConvWeights{};
    blocks_.clear();
    policyConv_ = ConvWeights{};
    policyOut_ = ConvWeights{};
    valueConv_ = ConvWeights{};
    valueFc1_ = LinearWeights{};
    valueFc2_ = LinearWeights{};
    a_.clear();
    b_.clear();
    c_.clear();
    im2col_.clear();
    policyMid_.clear();
    valuePlane_.clear();
    hidden_.clear();

    std::vector<uint8_t> raw;
    if (!readModelFile(path, raw, error)) {
        return false;
    }
    if (raw.size() < kHeaderSize || std::memcmp(raw.data(), kMagic, sizeof(kMagic)) != 0) {
        error = "not a GMKNET1 model file (bad magic)";
        return false;
    }

    ByteReader reader(raw);
    if (!reader.skip(sizeof(kMagic))) {
        error = "truncated model header";
        return false;
    }

    uint32_t version = 0;
    uint32_t headerSize = 0;
    uint32_t boardSize = 0;
    uint32_t inChannels = 0;
    uint32_t channels = 0;
    uint32_t blockCount = 0;
    uint32_t valueHidden = 0;
    uint32_t tensorCount = 0;
    if (!reader.u32(version) || !reader.u32(headerSize) || !reader.u32(boardSize) ||
        !reader.u32(inChannels) || !reader.u32(channels) || !reader.u32(blockCount) ||
        !reader.u32(valueHidden) || !reader.u32(tensorCount)) {
        error = "truncated model header";
        return false;
    }
    if (version != kVersion) {
        error = "unsupported model version " + std::to_string(version);
        return false;
    }
    if (headerSize != kHeaderSize) {
        error = "unexpected model header size";
        return false;
    }
    if (boardSize != static_cast<uint32_t>(kBoardSize)) {
        error = "model board size must be 15";
        return false;
    }
    if (inChannels != 4) {
        error = "model input plane count must be 4";
        return false;
    }
    if (channels == 0 || channels > 1024) {
        error = "unsupported channel count";
        return false;
    }
    if (blockCount > 256) {
        error = "unsupported residual block count";
        return false;
    }
    if (valueHidden == 0 || valueHidden > 65536) {
        error = "unsupported value head size";
        return false;
    }
    const uint64_t expectedTensors = 2ull + 4ull * blockCount + 4ull + 6ull;
    if (tensorCount != expectedTensors) {
        error = "unexpected tensor count in model file";
        return false;
    }

    TensorMap tensors;
    tensors.reserve(tensorCount);
    for (uint32_t t = 0; t < tensorCount; ++t) {
        uint32_t nameLength = 0;
        if (!reader.u32(nameLength) || nameLength == 0 || nameLength > 128) {
            error = "invalid tensor name length";
            return false;
        }
        std::string name(nameLength, '\0');
        if (!reader.read(name.data(), nameLength)) {
            error = "truncated tensor name";
            return false;
        }

        uint32_t ndim = 0;
        if (!reader.u32(ndim) || ndim == 0 || ndim > 4) {
            error = "invalid tensor rank for '" + name + "'";
            return false;
        }
        Tensor tensor;
        tensor.shape.resize(ndim);
        uint64_t elements = 1;
        for (uint32_t d = 0; d < ndim; ++d) {
            if (!reader.u32(tensor.shape[d])) {
                error = "truncated tensor shape for '" + name + "'";
                return false;
            }
            if (tensor.shape[d] == 0) {
                error = "zero-sized tensor dimension for '" + name + "'";
                return false;
            }
            elements *= tensor.shape[d];
            if (elements > kMaxTensorElements) {
                error = "tensor '" + name + "' is too large";
                return false;
            }
        }

        uint32_t dtype = 0;
        uint64_t byteCount = 0;
        if (!reader.u32(dtype) || !reader.u64(byteCount)) {
            error = "truncated tensor metadata for '" + name + "'";
            return false;
        }
        if (dtype != 0) {
            error = "tensor '" + name + "' is not float32";
            return false;
        }
        if (byteCount != elements * 4ull) {
            error = "tensor '" + name + "' has inconsistent byte count";
            return false;
        }
        if (byteCount > reader.remaining()) {
            error = "truncated tensor data for '" + name + "'";
            return false;
        }
        tensor.data.resize(static_cast<size_t>(elements));
        if (!reader.read(tensor.data.data(), static_cast<size_t>(byteCount))) {
            error = "truncated tensor data for '" + name + "'";
            return false;
        }
        if (!tensors.emplace(name, std::move(tensor)).second) {
            error = "duplicate tensor '" + name + "'";
            return false;
        }
    }
    if (reader.remaining() != 0) {
        error = "unexpected trailing bytes in model file";
        return false;
    }

    if (!loadConv(tensors, "stem", static_cast<int>(inChannels), static_cast<int>(channels), 3,
                  stem_, error)) {
        return false;
    }

    blocks_.resize(blockCount);
    for (uint32_t i = 0; i < blockCount; ++i) {
        const std::string prefix = "blocks." + std::to_string(i);
        ResidualBlockWeights& block = blocks_[i];
        if (!loadConv(tensors, prefix + ".conv1", static_cast<int>(channels),
                      static_cast<int>(channels), 3, block.conv1, error)) {
            return false;
        }
        if (!loadConv(tensors, prefix + ".conv2", static_cast<int>(channels),
                      static_cast<int>(channels), 3, block.conv2, error)) {
            return false;
        }
    }

    if (!loadConv(tensors, "policy.conv", static_cast<int>(channels), 2, 1, policyConv_, error) ||
        !loadConv(tensors, "policy.out", 2, 1, 1, policyOut_, error) ||
        !loadConv(tensors, "value.conv", static_cast<int>(channels), 1, 1, valueConv_, error) ||
        !loadLinear(tensors, "value.fc1", kCells, static_cast<int>(valueHidden),
                    valueFc1_, error) ||
        !loadLinear(tensors, "value.fc2", static_cast<int>(valueHidden), 1,
                    valueFc2_, error)) {
        return false;
    }
    if (!tensors.empty()) {
        error = "unexpected extra tensors in model file";
        return false;
    }

    info_.boardSize = static_cast<int>(boardSize);
    info_.inChannels = static_cast<int>(inChannels);
    info_.channels = static_cast<int>(channels);
    info_.blocks = static_cast<int>(blockCount);
    info_.valueHidden = static_cast<int>(valueHidden);
    info_.tensorCount = static_cast<int>(tensorCount);

    weightCount_ = 0;
    auto addConv = [this](const ConvWeights& conv) {
        weightCount_ += conv.w.size() + conv.b.size();
    };
    auto addLinear = [this](const LinearWeights& linear) {
        weightCount_ += linear.w.size() + linear.b.size();
    };
    addConv(stem_);
    for (const ResidualBlockWeights& block : blocks_) {
        addConv(block.conv1);
        addConv(block.conv2);
    }
    addConv(policyConv_);
    addConv(policyOut_);
    addConv(valueConv_);
    addLinear(valueFc1_);
    addLinear(valueFc2_);

    const size_t activations = static_cast<size_t>(kCells) * info_.channels;
    a_.assign(activations, 0.0f);
    b_.assign(activations, 0.0f);
    c_.assign(activations, 0.0f);
    im2col_.assign(static_cast<size_t>(kCells) * 9 * info_.channels, 0.0f);
    policyMid_.assign(static_cast<size_t>(kCells) * 2, 0.0f);
    valuePlane_.assign(static_cast<size_t>(kCells), 0.0f);
    hidden_.assign(static_cast<size_t>(info_.valueHidden), 0.0f);
    return true;
}

void Model::gemm(const float* a, const float* weights, float* out, int m, int n, int k,
                 const float* bias, bool relu) const {
    for (int row = 0; row < m; ++row) {
        const float* aRow = a + static_cast<size_t>(row) * k;
        float* outRow = out + static_cast<size_t>(row) * n;
        for (int col = 0; col < n; ++col) {
            const float* wRow = weights + static_cast<size_t>(col) * k;
            float sum = bias != nullptr ? bias[col] : 0.0f;
            for (int i = 0; i < k; ++i) {
                sum += aRow[i] * wRow[i];
            }
            outRow[col] = (relu && !(sum > 0.0f)) ? 0.0f : sum;
        }
    }
}

void Model::conv3x3(const float* in, float* out, const ConvWeights& cw, bool relu) const {
    const int size = info_.boardSize;
    const int inChannels = cw.in;
    const int patch = 9 * inChannels;

    for (int r = 0; r < size; ++r) {
        for (int c = 0; c < size; ++c) {
            float* dst = im2col_.data() + static_cast<size_t>(r * size + c) * patch;
            for (int kh = 0; kh < 3; ++kh) {
                const int sr = r + kh - 1;
                for (int kw = 0; kw < 3; ++kw) {
                    const int sc = c + kw - 1;
                    float* dstChannel =
                        dst + static_cast<size_t>(kh * 3 + kw) * inChannels;
                    if (sr >= 0 && sr < size && sc >= 0 && sc < size) {
                        const float* src =
                            in + static_cast<size_t>(sr * size + sc) * inChannels;
                        std::copy(src, src + inChannels, dstChannel);
                    } else {
                        std::fill(dstChannel, dstChannel + inChannels, 0.0f);
                    }
                }
            }
        }
    }

    gemm(im2col_.data(), cw.w.data(), out, kCells, cw.out, patch, cw.b.data(), relu);
}

void Model::conv1x1(const float* in, float* out, const ConvWeights& cw, bool relu) const {
    gemm(in, cw.w.data(), out, kCells, cw.out, cw.in, cw.b.data(), relu);
}

void Model::linear(const float* in, float* out, const LinearWeights& lw, bool relu) const {
    for (int row = 0; row < lw.out; ++row) {
        const float* wRow = lw.w.data() + static_cast<size_t>(row) * lw.in;
        float sum = lw.b[static_cast<size_t>(row)];
        for (int i = 0; i < lw.in; ++i) {
            sum += wRow[i] * in[i];
        }
        out[row] = (relu && !(sum > 0.0f)) ? 0.0f : sum;
    }
}

void Model::forward(const float* input, float* policyLogits, float& value) const {
    if (info_.channels == 0 || a_.empty()) {
        std::fill(policyLogits, policyLogits + kCells, 0.0f);
        value = 0.0f;
        return;
    }

    conv3x3(input, a_.data(), stem_, true);

    const size_t actCount = a_.size();
    for (const ResidualBlockWeights& block : blocks_) {
        conv3x3(a_.data(), b_.data(), block.conv1, true);
        conv3x3(b_.data(), c_.data(), block.conv2, false);
        for (size_t i = 0; i < actCount; ++i) {
            const float sum = a_[i] + c_[i];
            a_[i] = sum > 0.0f ? sum : 0.0f;
        }
    }

    conv1x1(a_.data(), policyMid_.data(), policyConv_, true);
    conv1x1(policyMid_.data(), policyLogits, policyOut_, false);

    conv1x1(a_.data(), valuePlane_.data(), valueConv_, true);
    linear(valuePlane_.data(), hidden_.data(), valueFc1_, true);
    float rawValue = 0.0f;
    linear(hidden_.data(), &rawValue, valueFc2_, false);
    value = std::tanh(rawValue);
}

}  // namespace gmk
