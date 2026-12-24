// Hy4.1 Flash's vision encoder kernel (rt/hy_vision.h)
#include "hy_vision.h"

namespace {

// a block per patch
__global__ void k_pos(const float* table, int side, int py, int px, float* X, int n) {
    const int g = blockIdx.x / 4, r = blockIdx.x % 4;   // merge order: the 2 x 2 blocks row-major, each block's patches row-major
    const int y = g / (px / 2) * 2 + r / 2, x = g % (px / 2) * 2 + r % 2;
    const float fy = fmaxf((y + 0.5f) * (side / (py + 0.1f)) - 0.5f, 0.f), fx = fmaxf((x + 0.5f) * (side / (px + 0.1f)) - 0.5f, 0.f);
    const int y0 = min((int)fy, side - 1), x0 = min((int)fx, side - 1), y1 = min(y0 + 1, side - 1), x1 = min(x0 + 1, side - 1);
    const float dy = fy - y0, dx = fx - x0;
    const float *a = table + (size_t)(y0 * side + x0) * n, *b = table + (size_t)(y0 * side + x1) * n;
    const float *c = table + (size_t)(y1 * side + x0) * n, *d = table + (size_t)(y1 * side + x1) * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        X[(size_t)blockIdx.x * n + i] += (a[i] * (1 - dx) + b[i] * dx) * (1 - dy) + (c[i] * (1 - dx) + d[i] * dx) * dy;
}

}   // namespace

void hy_vis_pos(const float* table, int side, int py, int px, float* X, int n, cudaStream_t st) {
    k_pos<<<py * px, 256, 0, st>>>(table, side, py, px, X, n);
}
