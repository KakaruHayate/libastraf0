#pragma once

#include "kernels.h"

namespace af0 {

struct Norm {
    Floats gain, bias;
};

struct Block {
    Floats gain;
    Conv conv;
    Dense ffn[3];
};

struct Network {
    Conv stem;
    Dense projection;
    Norm first;
    Block encoder[4];
    Conv up;
    Block full[3];
    Norm last;
    Dense head;
};

struct BadModel {};
constexpr size_t max_model_bytes = 5 * 1024 * 1024;

void load_onnx(Network &net, const unsigned char *data, size_t size);

} // namespace af0
