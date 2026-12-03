#include "cuda_preprocessor.hpp"
#include <cstdio>
#include <cmath>

// ─────────────────────────────────────────────────────────────────────────────
// YUYV → NCHW RGB float32  +  Letterbox  +  Normalize
//
// YUYV 内存布局（每 4 字节描述 2 个像素）：
//   byte 0 = Y0,  byte 1 = U,  byte 2 = Y1,  byte 3 = V
//
// BT.601 色彩矩阵（全量程，0-255）：
//   R = clamp(Y + 1.402*(V-128))
//   G = clamp(Y - 0.344*(U-128) - 0.714*(V-128))
//   B = clamp(Y + 1.772*(U-128))
// ─────────────────────────────────────────────────────────────────────────────

__device__ __forceinline__ void yuv2rgb_bt601(
    uint8_t Y, uint8_t U, uint8_t V,
    float& r, float& g, float& b)
{
    float y = static_cast<float>(Y);
    float u = static_cast<float>(U) - 128.0f;
    float v = static_cast<float>(V) - 128.0f;

    r = __saturatef((y + 1.402f * v)              / 255.0f);
    g = __saturatef((y - 0.344f * u - 0.714f * v) / 255.0f);
    b = __saturatef((y + 1.772f * u)               / 255.0f);
}

__global__ void yuyv_to_nchw_rgb_letterbox_kernel(
    const uint8_t* __restrict__ yuyv,
    float*         __restrict__ out,
    int src_w, int src_h,
    int net_w, int net_h,
    float scale,
    int pad_x, int pad_y,
    int scaled_w, int scaled_h)
{
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= net_w || oy >= net_h) return;

    float r, g, b;

    int img_x = ox - pad_x;
    int img_y = oy - pad_y;

    if (img_x < 0 || img_x >= scaled_w || img_y < 0 || img_y >= scaled_h) {
        r = g = b = 114.0f / 255.0f;
    } else {
        int sx = static_cast<int>(img_x / scale + 0.5f);
        int sy = static_cast<int>(img_y / scale + 0.5f);
        sx = min(max(sx, 0), src_w - 1);
        sy = min(max(sy, 0), src_h - 1);

        int pair_offset = sy * src_w * 2 + (sx & ~1) * 2;
        uint8_t Y0 = yuyv[pair_offset + 0];
        uint8_t U  = yuyv[pair_offset + 1];
        uint8_t Y1 = yuyv[pair_offset + 2];
        uint8_t V  = yuyv[pair_offset + 3];
        uint8_t Y  = (sx & 1) ? Y1 : Y0;

        yuv2rgb_bt601(Y, U, V, r, g, b);
    }

    int pixel_idx = oy * net_w + ox;
    out[0 * net_h * net_w + pixel_idx] = r;
    out[1 * net_h * net_w + pixel_idx] = g;
    out[2 * net_h * net_w + pixel_idx] = b;
}

// ─────────────────────────────────────────────────────────────────────────────

CudaPreprocessor::~CudaPreprocessor() { destroy(); }

bool CudaPreprocessor::init(int src_w, int src_h, int net_w, int net_h) {
    float scale = std::min(
        static_cast<float>(net_w) / src_w,
        static_cast<float>(net_h) / src_h);

    int scaled_w = static_cast<int>(src_w * scale);
    int scaled_h = static_cast<int>(src_h * scale);
    int pad_x = (net_w - scaled_w) / 2;
    int pad_y = (net_h - scaled_h) / 2;

    lb_ = {scale, pad_x, pad_y, src_w, src_h, net_w, net_h};

    size_t sz = 1ull * 3 * net_h * net_w * sizeof(float);
    cudaError_t err = cudaMalloc(&output_dev_, sz);
    if (err != cudaSuccess) {
        fprintf(stderr, "[PreProc] cudaMalloc failed: %s\n",
                cudaGetErrorString(err));
        return false;
    }

    printf("[PreProc] letterbox: scale=%.4f pad_x=%d pad_y=%d "
           "scaled=%dx%d net=%dx%d\n",
           scale, pad_x, pad_y, scaled_w, scaled_h, net_w, net_h);
    return true;
}

void CudaPreprocessor::destroy() {
    if (output_dev_) { cudaFree(output_dev_); output_dev_ = nullptr; }
}

float* CudaPreprocessor::process(const void* yuyv_dev, cudaStream_t stream) {
    const auto& lb = lb_;
    int scaled_w = static_cast<int>(lb.src_w * lb.scale);
    int scaled_h = static_cast<int>(lb.src_h * lb.scale);

    dim3 block(32, 32);
    dim3 grid(
        (lb.dst_w + block.x - 1) / block.x,
        (lb.dst_h + block.y - 1) / block.y);

    yuyv_to_nchw_rgb_letterbox_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(yuyv_dev),
        output_dev_,
        lb.src_w, lb.src_h,
        lb.dst_w, lb.dst_h,
        lb.scale, lb.pad_x, lb.pad_y,
        scaled_w, scaled_h);

    return output_dev_;
}
