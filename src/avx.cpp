#include "avx_kernels.h"

namespace af0 {
const Kernels &avx_kernels() {
    static const Kernels impl{"avx", dense, stem, depthwise, swiglu,
                              layer_norm, rms_norm, peak_bin};
    return impl;
}
} // namespace af0
