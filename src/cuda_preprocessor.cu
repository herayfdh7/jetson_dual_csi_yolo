#include "cuda_preprocessor.hpp"
#include <cstdio>
#include <cmath>

// ─────────────────────────────────────────────────────────────────────────────
// RAW Bayer → NCHW RGB float32  +  Letterbox  +  Normalize
//
// 输入：16 位容器里的 10 bit Bayer（IMX219 左对齐，有效值 0~65535）
// 输出：NCHW RGB float，值域 0~1
//
// 去马赛克策略：以 2x2 Bayer 四元组为采样单元
//   RGGB (IMX219 / RG10):     BGGR (OV5647 / BG10):
//     [R G]                     [B G]
//     [G B]                     [G R]
//   绿点有两个，取平均；R / B 各取一个点。
//
// 缩放插值：对「四元组网格」做双线性，而不是对原始像素做最近邻。
//   缩放比 1/3 时，一个输出像素横跨 3 个输入像素、即 1.5 个四元组，
//   用四元组网格做双线性可以避免锯齿，也不会踩到奇偶对齐的坑。
// ─────────────────────────────────────────────────────────────────────────────

#define RAW_MAX 65535.0f

__device__ __forceinline__ void bayer_quad_rgb(
    const unsigned short* __restrict__ raw,
    int w, int h,
    int qx, int qy,
    int rggb,
    float& r, float& g, float& b)
{
    // 四元组左上角坐标，钳到合法范围（至少留出 2x2）
    int x0 = qx * 2;
    int y0 = qy * 2;
    x0 = min(max(x0, 0), w - 2);
    y0 = min(max(y0, 0), h - 2);

    const unsigned short* p0 = raw + y0 * w + x0;
    const unsigned short* p1 = p0 + w;

    float c00 = static_cast<float>(p0[0]);
    float c01 = static_cast<float>(p0[1]);
    float c10 = static_cast<float>(p1[0]);
    float c11 = static_cast<float>(p1[1]);

    // RGGB: 左上角是 R、右下角是 B；BGGR 正好相反
    float vr = rggb ? c00 : c11;
    float vb = rggb ? c11 : c00;

    const float inv = 1.0f / RAW_MAX;
    r = vr * inv;
    g = 0.5f * (c01 + c10) * inv;   // 两个绿点平均
    b = vb * inv;
}

__global__ void bayer_to_nchw_rgb_letterbox_kernel(
    const unsigned short* __restrict__ raw,
    float* __restrict__ out,
    int src_w, int src_h,
    int net_w, int net_h,
    float scale,
    int pad_x, int pad_y,
    int scaled_w, int scaled_h,
    int rggb)
{
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= net_w || oy >= net_h) return;

    float r, g, b;

    int img_x = ox - pad_x;
    int img_y = oy - pad_y;

    if (img_x < 0 || img_x >= scaled_w || img_y < 0 || img_y >= scaled_h) {
        // Letterbox 灰边，114/255 与 Ultralytics 训练时一致
        r = g = b = 114.0f / 255.0f;
    } else {
        // 输出像素中心 → 源图坐标
        float sx = (static_cast<float>(img_x) + 0.5f) / scale - 0.5f;
        float sy = (static_cast<float>(img_y) + 0.5f) / scale - 0.5f;

        // 源图坐标 → 四元组网格坐标
        float fx = sx * 0.5f - 0.5f;
        float fy = sy * 0.5f - 0.5f;

        int   qx0 = static_cast<int>(floorf(fx));
        int   qy0 = static_cast<int>(floorf(fy));
        float ax  = fx - static_cast<float>(qx0);
        float ay  = fy - static_cast<float>(qy0);

        float r00, g00, b00, r10, g10, b10, r01, g01, b01, r11, g11, b11;
        bayer_quad_rgb(raw, src_w, src_h, qx0,     qy0,     rggb, r00, g00, b00);
        bayer_quad_rgb(raw, src_w, src_h, qx0 + 1, qy0,     rggb, r10, g10, b10);
        bayer_quad_rgb(raw, src_w, src_h, qx0,     qy0 + 1, rggb, r01, g01, b01);
        bayer_quad_rgb(raw, src_w, src_h, qx0 + 1, qy0 + 1, rggb, r11, g11, b11);

        float w00 = (1.0f - ax) * (1.0f - ay);
        float w10 = ax * (1.0f - ay);
        float w01 = (1.0f - ax) * ay;
        float w11 = ax * ay;

        r = r00 * w00 + r10 * w10 + r01 * w01 + r11 * w11;
        g = g00 * w00 + g10 * w10 + g01 * w01 + g11 * w11;
        b = b00 * w00 + b10 * w10 + b01 * w01 + b11 * w11;
    }

    int idx = oy * net_w + ox;
    out[0 * net_h * net_w + idx] = r;
    out[1 * net_h * net_w + idx] = g;
    out[2 * net_h * net_w + idx] = b;
}

// ─────────────────────────────────────────────────────────────────────────────

CudaPreprocessor::~CudaPreprocessor() { destroy(); }

bool CudaPreprocessor::init(int src_w, int src_h, int net_w, int net_h, bool rggb) {
    rggb_ = rggb;

    float scale_w = static_cast<float>(net_w) / static_cast<float>(src_w);
    float scale_h = static_cast<float>(net_h) / static_cast<float>(src_h);
    float scale   = fminf(scale_w, scale_h);

    // 让「受限的那一维」精确等于网络尺寸，另一维四舍五入。
    // 直接 (int)(src*scale) 会在 1920x1080 上得到 639x359，
    // 于是右边和下边各有 1 像素被当成 padding，平白丢掉一线图像。
    int scaled_w, scaled_h;
    if (scale_w <= scale_h) {
        scaled_w = net_w;
        scaled_h = static_cast<int>(lroundf(static_cast<float>(src_h) * scale));
    } else {
        scaled_h = net_h;
        scaled_w = static_cast<int>(lroundf(static_cast<float>(src_w) * scale));
    }

    int pad_x = (net_w - scaled_w) / 2;
    int pad_y = (net_h - scaled_h) / 2;

    lb_ = {scale, pad_x, pad_y, src_w, src_h, net_w, net_h, scaled_w, scaled_h};

    size_t sz = 1ull * 3 * net_h * net_w * sizeof(float);
    cudaError_t err = cudaMalloc(&output_dev_, sz);
    if (err != cudaSuccess) {
        fprintf(stderr, "[PreProc] cudaMalloc failed: %s\n",
                cudaGetErrorString(err));
        return false;
    }

    printf("[PreProc] bayer=%s letterbox: scale=%.4f pad_x=%d pad_y=%d "
           "scaled=%dx%d net=%dx%d\n",
           rggb ? "RGGB" : "BGGR",
           scale, pad_x, pad_y, scaled_w, scaled_h, net_w, net_h);
    return true;
}

void CudaPreprocessor::destroy() {
    if (output_dev_) { cudaFree(output_dev_); output_dev_ = nullptr; }
}

float* CudaPreprocessor::process(const void* raw_dev, cudaStream_t stream) {
    const auto& lb = lb_;

    dim3 block(32, 32);
    dim3 grid(
        (lb.dst_w + block.x - 1) / block.x,
        (lb.dst_h + block.y - 1) / block.y);

    bayer_to_nchw_rgb_letterbox_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const unsigned short*>(raw_dev),
        output_dev_,
        lb.src_w, lb.src_h,
        lb.dst_w, lb.dst_h,
        lb.scale, lb.pad_x, lb.pad_y,
        lb.scaled_w, lb.scaled_h,
        rggb_ ? 1 : 0);

    return output_dev_;
}
