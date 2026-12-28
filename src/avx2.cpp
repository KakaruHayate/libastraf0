#define ASTRAF0_USE_FMA
#include "avx_kernels.h"

namespace af0 {
const Kernels &avx2_kernels() {
    static const Kernels impl{"avx2+fma", dense, stem, depthwise, swiglu,
                              layer_norm, rms_norm, peak_bin};
    return impl;
}
} // namespace af0
