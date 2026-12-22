#include <cmath>
#include <cstdint>
#include <limits>

extern "C" __declspec(dllexport) int inferx_rms_v1(
    const float* x, const float* weight, float* out,
    std::size_t rows, std::size_t width, float eps) noexcept {
    if (!x || !weight || !out || !rows || !width || !(eps > 0) ||
        !std::isfinite(eps) ||
        rows > std::numeric_limits<std::size_t>::max() / sizeof(float) / width)
        return 1;
    for (std::size_t r = 0; r < rows; ++r) {
        double sum = 0;
        for (std::size_t i = 0; i < width; ++i)
            sum += static_cast<double>(x[i]) * x[i];
        const float scale = 1.f / std::sqrt(static_cast<float>(sum / width) + eps);
        for (std::size_t i = 0; i < width; ++i)
            out[i] = x[i] * scale * weight[i];
        x += width;
        out += width;
    }
    return 0;
}
