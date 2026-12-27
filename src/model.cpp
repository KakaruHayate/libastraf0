#include "model.h"

#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>

namespace af0 {
namespace {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "IEEE float32 required");

uint32_t crc32(const unsigned char *data, size_t bytes) {
    static const auto table = [] {
        std::array<uint32_t, 256> lut{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t r = i;
            for (int k = 0; k < 8; ++k)
                r = (r >> 1) ^ ((r & 1) ? 0xedb88320u : 0u);
            lut[i] = r;
        }
        return lut;
    }();
    uint32_t r = 0xffffffffu;
    for (size_t i = 0; i < bytes; ++i)
        r = table[(r ^ data[i]) & 255] ^ (r >> 8);
    return ~r;
}

// Only the canonical protobuf subset produced by tools/export_model.py is
// supported. All field numbers, dimensions and allocation sizes are fixed.
struct Message {
    const unsigned char *p, *end;

    void finish() const {
        if (p != end) throw BadModel{};
    }

    unsigned number() {
        // File sizes, tags and dimensions all fit in four varint bytes.
        unsigned value = 0;
        for (int shift = 0; shift < 28 && p != end; shift += 7) {
            unsigned byte = *p++;
            value |= (byte & 127) << shift;
            if (byte < 128) return value;
        }
        throw BadModel{};
    }

    void integer(unsigned field, unsigned expected) {
        if (number() != field * 8 || number() != expected) throw BadModel{};
    }

    Message bytes(unsigned field) {
        if (number() != field * 8 + 2) throw BadModel{};
        unsigned n = number();
        if (n > size_t(end - p)) throw BadModel{};
        const auto *start = p;
        p += n;
        return {start, p};
    }

    std::string_view string(unsigned field) {
        auto s = bytes(field);
        return {reinterpret_cast<const char *>(s.p), size_t(s.end - s.p)};
    }
};

struct Weights {
    Message graph;
    bool q8;

    template<class T = float>
    std::vector<T> tensor(const std::string &key, std::initializer_list<int> shape) {
        auto t = graph.bytes(5); // GraphProto.initializer
        size_t count = 1;
        for (int d : shape) {
            t.integer(1, d);
            count *= d;
        }
        t.integer(2, sizeof(T) == 4 ? 1 : 3); // FLOAT or INT8
        if (t.string(8) != key) throw BadModel{};
        auto raw = t.bytes(9);
        t.finish();
        if (size_t(raw.end - raw.p) != count * sizeof(T)) throw BadModel{};
        std::vector<T> v(count);
        std::memcpy(v.data(), raw.p, count * sizeof(T));
        if constexpr (sizeof(T) == 4)
            for (float f : v)
                if (!std::isfinite(f)) throw BadModel{};
        return v;
    }

    Norm norm(const std::string &key) {
        return {tensor(key + ".weight", {dim}), tensor(key + ".bias", {dim})};
    }

    Conv conv(const std::string &key, int width) {
        auto w = tensor(key + ".weight", {dim, 1, width});
        Conv c{Floats(w.size()), tensor(key + ".bias", {dim})};
        for (int i = 0; i < dim; ++i)
            for (int k = 0; k < width; ++k)
                c.weights[k * dim + i] = w[i * width + k];
        return c;
    }

    // Convert ONNX [out,in] into [out/16,in,16] once, including zero padding
    // for the last eight lanes of the output layer. The stem writes [freq,channel].
    template<class T>
    std::vector<T> pack(const std::vector<T> &src, int rows, const Dense &d) {
        std::vector<T> dst(d.outputs * d.inputs);
        for (int j = 0; j < rows; ++j) {
            for (int i = 0; i < d.inputs; ++i) {
                const int k = d.inputs == stem_width ? (i % 8) * 64 + i / 8 : i;
                dst[(j / tile * d.inputs + i) * tile + j % tile] = src[j * d.inputs + k];
            }
        }
        return dst;
    }

    Dense dense(const std::string &key, int inputs, int rows, bool quantized = false) {
        Dense d{};
        d.inputs = inputs;
        d.outputs = (rows + tile - 1) / tile * tile;
        if (quantized) {
            d.quantized = pack(tensor<int8_t>(key + ".int8", {rows, inputs}), rows, d);
            d.scales = tensor(key + ".scale", {rows});
            for (float s : d.scales)
                if (s <= 0.f) throw BadModel{};
        } else {
            d.weights = pack(tensor(key + ".weight", {rows, inputs}), rows, d);
        }
        d.bias = tensor(key + ".bias", {rows});
        d.bias.resize(d.outputs);
        return d;
    }

    void block(Block &b, const std::string &key) {
        b.gain = tensor(key + ".norm.weight", {dim});
        b.conv = conv(key + ".depthwise_conv", 2 * radius + 1);
        b.ffn[0] = dense(key + ".ffn.0", dim, 2 * dim, q8);
        b.ffn[1] = dense(key + ".ffn.2", dim, 2 * dim, q8);
        b.ffn[2] = dense(key + ".ffn.4", dim, dim, q8);
    }

    void load(Network &net) {
        auto w = tensor("stem.conv.weight", {8, 1, 5, 3});
        net.stem = {Floats(w.size()), tensor("stem.conv.bias", {8})};
        for (int c = 0; c < 8; ++c)
            for (int f = 0; f < 5; ++f)
                for (int t = 0; t < 3; ++t)
                    net.stem.weights[(t * 5 + f) * 8 + c] = w[(c * 5 + f) * 3 + t];
        net.projection = dense("stem.proj", stem_width, dim);
        net.first = norm("stem.norm");
        for (int i = 0; i < 4; ++i) block(net.encoder[i], "encoder." + std::to_string(i));
        net.up = conv("up", 4);
        for (int i = 0; i < 3; ++i) block(net.full[i], "full." + std::to_string(i));
        net.last = norm("full.3");
        net.head = dense("output", dim, ASTRAF0_PITCH_BINS);
        // onnxsim lifts constants into initializers and infers intermediate shapes.
        while (graph.p != graph.end && *graph.p == 42) graph.bytes(5);
        graph.bytes(11); // input
        graph.bytes(12); // output
        while (graph.p != graph.end && *graph.p == 106) graph.bytes(13);
        graph.finish();
    }
};

} // namespace

void load_onnx(Network &net, const unsigned char *data, size_t size) {
    const uint16_t one = 1;
    if (size > max_model_bytes || *reinterpret_cast<const unsigned char *>(&one) != 1)
        throw BadModel{};
    Message model{data, data + size};
    model.integer(1, 8); // ONNX IR version
    if (model.string(2) != "libastraf0") throw BadModel{};
    model.integer(5, 1); // native model layout
    auto graph = model.bytes(7);
    auto opset = model.bytes(8);
    if (!opset.string(1).empty()) throw BadModel{};
    opset.integer(2, 17);
    opset.finish();

    const auto payload = size_t(model.p - data);
    auto prop = model.bytes(14);
    model.finish();
    if (prop.string(1) != "libastraf0.crc32") throw BadModel{};
    const auto hex = prop.string(2);
    prop.finish();
    uint32_t expected = 0;
    auto result = std::from_chars(hex.data(), hex.data() + hex.size(), expected, 16);
    if (hex.size() != 8 || result.ec != std::errc{} || result.ptr != hex.data() + 8 ||
        expected != crc32(data, payload)) throw BadModel{};

    // The graph is for ONNX consumers. Native execution uses the fixed network.
    while (graph.p != graph.end && *graph.p == 10) graph.bytes(1);
    auto name = graph.string(2);
    if (name != "AstraF0 FP32" && name != "AstraF0 Q8") throw BadModel{};
    Weights{graph, name == "AstraF0 Q8"}.load(net);
}

} // namespace af0
