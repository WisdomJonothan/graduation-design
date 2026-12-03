// Verify CUDA U4 x U4 group products and zero-point correction on Ampere.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include "cutlass/gemm/device/gemm_batched.h"

using U4 = cutlass::uint4b_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Gemm = cutlass::gemm::device::GemmBatched<U4, Row, U4, Col, int32_t, Row, int32_t,
                                               cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80>;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cutlass::Status status) {
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error(cutlassGetStatusString(status));
    }
}

template <typename T>
struct Buffer {
    explicit Buffer(size_t size) : size(size) { check(cudaMalloc(&data, size * sizeof(T))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void upload(const std::vector<T>& host) {
        check(cudaMemcpy(data, host.data(), size * sizeof(T), cudaMemcpyHostToDevice));
    }

    std::vector<T> download() const {
        std::vector<T> host(size);
        check(cudaMemcpy(host.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }

    size_t size;
    T* data;
};

std::vector<uint8_t> pack(const std::vector<uint8_t>& values) {
    std::vector<uint8_t> packed(values.size() / 2);
    for (size_t i = 0; i < packed.size(); ++i) {
        packed[i] = values[2 * i] | (values[2 * i + 1] << 4);
    }
    return packed;
}

__global__ void scale_groups(const int32_t* partials, const int32_t* a_sum,
                             const int32_t* b_sum, const float* a_scale, const float* b_scale,
                             float* output, int m, int n, int groups, int width) {
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= m * n) return;
    int row = cell / n;
    int col = cell % n;
    float total = 0;
    for (int group = 0; group < groups; ++group) {
        int stride = group * m * n;
        int corrected = partials[stride + cell] - 7 * (a_sum[group * m + row] + b_sum[group * n + col])
                        + 49 * width;
        total += corrected * a_scale[group * m + row];
    }
    output[cell] = total * b_scale[col];
}

__device__ uint32_t packed_fragment(const uint32_t* matrix, int row, int rows, int words,
                                    int group, int offset) {
    return row < rows ? matrix[(group * rows + row) * words + offset] : 0;
}

// PTX m16n8k64 distributes one 16x8 output tile across a warp.
__global__ void fused_u4(const uint32_t* a, const uint32_t* b, const int32_t* a_sum,
                         const int32_t* b_sum, const float* a_scale, const float* b_scale,
                         float* output, int m, int n, int groups, int width) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int col_tiles = (n + 7) / 8;
    if (warp >= ((m + 15) / 16) * col_tiles) return;
    const int lane = threadIdx.x % 32;
    const int group_lane = lane / 4;
    const int thread_lane = lane % 4;
    const int tile_row = 16 * (warp / col_tiles);
    const int tile_col = 8 * (warp % col_tiles);
    const int a_row = tile_row + group_lane;
    const int b_col = tile_col + group_lane;
    const int output_col = tile_col + 2 * thread_lane;
    const int words = width / 8;
    float sum[4] = {0, 0, 0, 0};
    for (int group = 0; group < groups; ++group) {
        int32_t dot[4] = {0, 0, 0, 0};
        for (int unit = 0; unit < words; unit += 8) {
            int offset = unit + thread_lane;
            uint32_t a0 = packed_fragment(a, a_row, m, words, group, offset);
            uint32_t a1 = packed_fragment(a, a_row + 8, m, words, group, offset);
            uint32_t a2 = packed_fragment(a, a_row, m, words, group, offset + 4);
            uint32_t a3 = packed_fragment(a, a_row + 8, m, words, group, offset + 4);
            uint32_t b0 = packed_fragment(b, b_col, n, words, group, offset);
            uint32_t b1 = packed_fragment(b, b_col, n, words, group, offset + 4);
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(dot[0]), "+r"(dot[1]), "+r"(dot[2]), "+r"(dot[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row = a_row + (i >= 2 ? 8 : 0);
            int col = output_col + i % 2;
            if (row < m && col < n) {
                int corrected = dot[i] - 7 * (a_sum[group * m + row] + b_sum[group * n + col])
                                + 49 * width;
                sum[i] += corrected * a_scale[group * m + row];
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = a_row + (i >= 2 ? 8 : 0);
        int col = output_col + i % 2;
        if (row < m && col < n) output[row * n + col] = sum[i] * b_scale[col];
    }
}

void verify_inputs(int width, int m, int n, int k,
                   const std::vector<uint8_t>& a, const std::vector<uint8_t>& b,
                   const std::vector<float>& a_scale, const std::vector<float>& b_scale) {
    const int groups = k / width;
    const auto packed_a = pack(a);
    const auto packed_b = pack(b);
    std::vector<int32_t> a_sum(groups * m), b_sum(groups * n);
    for (int row = 0; row < groups * m; ++row) {
        for (int axis = 0; axis < width; ++axis) a_sum[row] += a[row * width + axis];
    }
    for (int col = 0; col < groups * n; ++col) {
        for (int axis = 0; axis < width; ++axis) b_sum[col] += b[col * width + axis];
    }

    Buffer<uint8_t> device_a(packed_a.size()), device_b(packed_b.size());
    Buffer<int32_t> device_a_sum(a_sum.size()), device_b_sum(b_sum.size()), device_partial(m * n * groups);
    Buffer<float> device_a_scale(a_scale.size()), device_b_scale(b_scale.size()), device_out(m * n), device_fused(m * n);
    device_a.upload(packed_a);
    device_b.upload(packed_b);
    device_a_sum.upload(a_sum);
    device_b_sum.upload(b_sum);
    device_a_scale.upload(a_scale);
    device_b_scale.upload(b_scale);
    Gemm gemm;
    Gemm::Arguments args(
        {m, n, width}, {reinterpret_cast<const U4*>(device_a.data), Row(width)}, m * width,
        {reinterpret_cast<const U4*>(device_b.data), Col(width)}, n * width,
        {device_partial.data, Row(n)}, m * n, {device_partial.data, Row(n)}, m * n,
        {1, 0}, groups);
    check(gemm.can_implement(args));
    check(gemm(args));
    scale_groups<<<(m * n + 127) / 128, 128>>>(
        device_partial.data, device_a_sum.data, device_b_sum.data, device_a_scale.data, device_b_scale.data,
        device_out.data, m, n, groups, width);
    check(cudaGetLastError());
    int output_tiles = ((m + 15) / 16) * ((n + 7) / 8);
    fused_u4<<<(output_tiles + 3) / 4, 128>>>(
        reinterpret_cast<const uint32_t*>(device_a.data),
        reinterpret_cast<const uint32_t*>(device_b.data),
        device_a_sum.data, device_b_sum.data, device_a_scale.data, device_b_scale.data,
        device_fused.data, m, n, groups, width);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    auto partials = device_partial.download();
    auto output = device_out.download();
    auto fused = device_fused.download();

    double max_error = 0;
    double max_fused_error = 0;
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            double expected = 0;
            for (int group = 0; group < groups; ++group) {
                int raw = 0, corrected = 0;
                for (int axis = 0; axis < width; ++axis) {
                    int a_code = a[(group * m + row) * width + axis];
                    int b_code = b[(group * n + col) * width + axis];
                    raw += a_code * b_code;
                    corrected += (a_code - 7) * (b_code - 7);
                }
                if (partials[(group * m + row) * n + col] != raw) {
                    throw std::runtime_error("Integer group product differs from the CPU reference");
                }
                expected += corrected * double(a_scale[group * m + row]) * double(b_scale[col]);
            }
            double error = std::abs(expected - output[row * n + col]);
            double fused_error = std::abs(expected - fused[row * n + col]);
            max_error = std::max(max_error, error);
            max_fused_error = std::max(max_fused_error, fused_error);
            if (std::max(error, fused_error) > 1e-4 * std::max(1.0, std::abs(expected))) {
                throw std::runtime_error("Scaled sum differs from the CPU reference");
            }
        }
    }
    std::cout << "m=" << m << " n=" << n << " k=" << k << " group_width=" << width
              << " exact_int32_values=" << partials.size() << " max_scaled_abs_error=" << max_error
              << " max_fused_abs_error=" << max_fused_error
              << " fused_partial_buffer_bytes=0" << "\n";
}

void verify_width(int width, int m, int n, int k) {
    std::mt19937 rng(2);
    std::uniform_int_distribution<int> range(0, 15);
    std::uniform_real_distribution<float> scale(.002f, .045f);
    std::vector<uint8_t> a(m * k), b(n * k);
    std::vector<float> a_scale((k / width) * m), b_scale(n);
    for (auto& code : a) code = range(rng);
    for (auto& code : b) code = range(rng);
    for (auto& entry : a_scale) entry = scale(rng);
    for (auto& entry : b_scale) entry = scale(rng);
    verify_inputs(width, m, n, k, a, b, a_scale, b_scale);
}

template <typename T>
std::vector<T> read_vector(std::ifstream& input, size_t size) {
    std::vector<T> values(size);
    if (!input.read(reinterpret_cast<char*>(values.data()), size * sizeof(T))) {
        throw std::runtime_error("Truncated INT4 fixture");
    }
    return values;
}

void verify_file(const char* filename) {
    std::ifstream input(filename, std::ios::binary);
    auto info = read_vector<uint32_t>(input, 4);
    int m = info[0], n = info[1], k = info[2], width = info[3];
    if (m < 1 || m > 128 || n < 4 || n > 4096 || n % 4 || k < 64 || k > 16384 ||
        (width != 64 && width != 128 && width != 256) || k % width) {
        throw std::runtime_error("Invalid fixture dimensions");
    }
    auto a = read_vector<uint8_t>(input, m * k);
    auto b = read_vector<uint8_t>(input, n * k);
    auto a_scale = read_vector<float>(input, (k / width) * m);
    auto b_scale = read_vector<float>(input, n);
    auto valid_scale = [](float value) { return std::isfinite(value) && value > 0; };
    if (input.peek() != std::ifstream::traits_type::eof() ||
        *std::max_element(a.begin(), a.end()) > 15 || *std::max_element(b.begin(), b.end()) > 15 ||
        !std::all_of(a_scale.begin(), a_scale.end(), valid_scale) ||
        !std::all_of(b_scale.begin(), b_scale.end(), valid_scale)) {
        throw std::runtime_error("Unexpected data in the INT4 fixture");
    }
    std::cout << filename << "\n";
    verify_inputs(width, m, n, k, a, b, a_scale, b_scale);
}

int main(int argc, char** argv) {
    try {
        cudaDeviceProp info;
        check(cudaGetDeviceProperties(&info, 0));
        check(cudaSetDevice(0));
        std::cout << info.name << " sm_" << info.major << info.minor << "\n";
        if (argc == 1) {
            for (int width : {64, 128, 256}) {
                verify_width(width, 32, 256, 2048);
                verify_width(width, 1, 260, 2048);
            }
        } else {
            for (int i = 1; i < argc; ++i) verify_file(argv[i]);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
