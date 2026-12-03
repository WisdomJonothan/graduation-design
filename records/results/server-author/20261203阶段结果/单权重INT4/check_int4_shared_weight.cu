// nvcc -std=c++17 -O2 -arch=sm_86 check_int4_shared_weight.cu -o check_shared
// ./check_shared real.bin edge.bin  (Ampere or later, matching binary architecture)
// Correctness probe. Each fixture owns one immutable packed W, all code golds stay on CPU.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
void check(cudaError_t e) { require(e == cudaSuccess, cudaGetErrorString(e)); }
size_t tracked_requested_bytes = 0, tracked_requested_peak = 0;

template<class T> using Vec = std::vector<T>;
template<class T> Vec<T> read_values(std::ifstream& f, size_t n) {
    Vec<T> out(n);
    f.read(reinterpret_cast<char*>(out.data()), n * sizeof(T));
    require(bool(f), "Truncated fixture");
    return out;
}
template<class T> struct Device {
    T* ptr = nullptr;
    size_t count;
    explicit Device(size_t n) : count(n) {
        check(cudaMalloc(&ptr, n*sizeof(T)));
        tracked_requested_bytes += n*sizeof(T);
        tracked_requested_peak = std::max(tracked_requested_peak, tracked_requested_bytes);
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(ptr); tracked_requested_bytes -= count*sizeof(T); }
    void upload(const Vec<T>& v) {
        require(v.size() == count, "Upload size");
        check(cudaMemcpy(ptr, v.data(), count*sizeof(T), cudaMemcpyHostToDevice));
    }
    Vec<T> download() const {
        Vec<T> out(count);
        check(cudaMemcpy(out.data(), ptr, count*sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

struct Gold {
    Vec<int32_t> raw, centered;
    Vec<double> scaled;
    Vec<float> sorted, canonical;
};
struct Fixture {
    int m, n, k, g;
    Vec<uint16_t> map, bsum, asum;
    Vec<uint8_t> w, a;
    Vec<float> sw, sa;
    Gold gold[2];
};
template<class T> void append(Vec<T>& to, const Vec<T>& from) {
    to.insert(to.end(), from.begin(), from.end());
}
int count_15(const Vec<uint8_t>& x) {
    int count = 0;
    for (auto v : x) count += ((v & 15) == 15) + ((v >> 4) == 15);
    return count;
}
Fixture load(const char* path, bool edge) {
    std::ifstream file(path, std::ios::binary);
    auto magic = read_values<char>(file, 4);
    require(std::string(magic.begin(), magic.end()) == "MQW1", "Bad header");
    auto h = read_values<uint32_t>(file, 5);
    require(h[0] == uint32_t(edge) && h[4] == 64, "Expected real then edge, group width 64");
    Fixture f{};
    require((!edge && h[1] == 16 && h[2] == 256 && h[3] == 2048) ||
            (edge && h[1] == 17 && h[2] == 13 && h[3] == 192), "Unexpected shape");
    f.m = h[1]; f.n = h[2]; f.k = h[3]; f.g = f.k/64;
    f.map = read_values<uint16_t>(file, f.k);
    auto order = f.map;
    std::sort(order.begin(), order.end());
    for (int j = 0; j < f.k; ++j) require(order[j] == j, "Non-permutation");
    f.w = read_values<uint8_t>(file, f.n*f.k/2);
    f.sw = read_values<float>(file, f.n);
    require(!edge || count_15(f.w) > 0, "Missing edge W code 15");
    for (int mod = 0; mod < 2; ++mod) {
        auto a = read_values<uint8_t>(file, f.m*f.k/2);
        require(!edge || count_15(a) > 0, "Missing edge A code 15");
        for (size_t j = 0; j < a.size(); j += 32) {
            unsigned sum = 0;
            for (size_t l = 0; l < 32; ++l) sum += (a[j+l] & 15) + (a[j+l] >> 4);
            f.asum.push_back(uint16_t(sum));
        }
        append(f.a, a);
        append(f.sa, read_values<float>(file, f.g*f.m));
        append(f.bsum, read_values<uint16_t>(file, f.g*f.n));
        auto& gold = f.gold[mod];
        gold.raw = read_values<int32_t>(file, f.g*f.m*f.n);
        gold.centered = read_values<int32_t>(file, f.g*f.m*f.n);
        gold.scaled = read_values<double>(file, f.m*f.n);
        gold.sorted = read_values<float>(file, f.m*f.n);
        gold.canonical = read_values<float>(file, f.m*f.n);
    }
    require(file.peek() == std::ifstream::traits_type::eof(), "Trailing fixture bytes");
    return f;
}

struct Row { int source, slot; };
__device__ uint32_t a_fragment(const uint32_t* a, const Row* rows, int group, int m,
                               int row, int count, int word) {
    return row < count ? a[(group*m + rows[row].source)*8 + word] : 0u;
}

// The image route gathers eight nibbles into one register. No unpacked/reordered bank.
template<bool Image> __device__ uint32_t w_fragment(const uint8_t* physical,
        const uint16_t* map, int group, int n, int col, int word) {
    if (col >= n) return 0;
    if constexpr (!Image)
        return reinterpret_cast<const uint32_t*>(physical)[(group*n + col)*8 + word];
    uint32_t fragment = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int p = map[group*64 + word*8 + i];
        const uint8_t packed = physical[((p/64)*n + col)*32 + (p%64)/2];
        fragment |= uint32_t((packed >> ((p%2)*4)) & 15) << (4*i);
    }
    return fragment;
}

// A warp uses one B fragment, so the host buckets rows by modality and scatters results.
template<bool Image> __global__ void projection(const uint8_t* a_bytes, const uint8_t* w,
        const uint16_t* map, const uint16_t* asum, const uint16_t* bsum,
        const float* sa, const float* sw, const Row* rows, int count,
        int m, int n, int groups, int slots, int32_t* raw, int32_t* centered, float* out) {
    constexpr int mod = Image ? 1 : 0;
    const int lane = threadIdx.x; // exactly one warp per block
    const int row0 = blockIdx.y*16 + lane/4, bcol = blockIdx.x*8 + lane/4;
    const int col0 = blockIdx.x*8 + 2*(lane%4), word = lane%4;
    const auto* a = reinterpret_cast<const uint32_t*>(a_bytes) + mod*groups*m*8;
    float accum[4] = {};
    for (int g = 0; g < groups; ++g) {
        const uint32_t a0 = a_fragment(a, rows, g, m, row0, count, word);
        const uint32_t a1 = a_fragment(a, rows, g, m, row0+8, count, word);
        const uint32_t a2 = a_fragment(a, rows, g, m, row0, count, word+4);
        const uint32_t a3 = a_fragment(a, rows, g, m, row0+8, count, word+4);
        const uint32_t b0 = w_fragment<Image>(w, map, g, n, bcol, word);
        const uint32_t b1 = w_fragment<Image>(w, map, g, n, bcol, word+4);
        int32_t d[4] = {};
        asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rr = row0 + (i >= 2 ? 8 : 0), col = col0 + i%2;
            if (rr < count && col < n) {
                const Row row = rows[rr];
                const int ai = (mod*groups + g)*m + row.source;
                const int bi = (mod*groups + g)*n + col;
                const int v = d[i] - 7*(asum[ai] + bsum[bi]) + 49*64;
                const int idx = (g*slots + row.slot)*n + col;
                raw[idx] = d[i];
                centered[idx] = v;
                accum[i] += v*sa[ai];
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int rr = row0 + (i >= 2 ? 8 : 0), col = col0 + i%2;
        if (rr < count && col < n) out[rows[rr].slot*n+col] = accum[i]*sw[col];
    }
}

struct Error {
    double diff2 = 0, ref2 = 0, max_abs = 0;
    void add(double v, double r) {
        require(std::isfinite(v) && std::isfinite(r), "Invalid float oracle or result");
        diff2 += (v-r)*(v-r); ref2 += r*r;
        max_abs = std::max(max_abs, std::abs(v-r));
    }
    double relative() const { return std::sqrt(diff2/std::max(1e-30,ref2)); }
};
struct Source { int mod, row; };
void verify(const char* path, bool edge) {
    require(tracked_requested_bytes == 0, "Previous fixture allocation still live");
    tracked_requested_peak = 0;
    auto f = load(path, edge);
    Device<uint8_t> dw(f.w.size()), da(f.a.size());
    Device<uint16_t> map(f.map.size()), asum(f.asum.size()), bsum(f.bsum.size());
    Device<float> sa(f.sa.size()), sw(f.sw.size());
    dw.upload(f.w); // only full W allocation and only W H2D memcpy for this fixture
    const uint8_t* const shared_w = dw.ptr;
    da.upload(f.a); map.upload(f.map); asum.upload(f.asum); bsum.upload(f.bsum);
    sa.upload(f.sa); sw.upload(f.sw);
    std::cout << "fixture=" << path << " W_allocs=1 W_uploads=1 W_ptr="
              << static_cast<const void*>(shared_w) << " W_bytes=" << f.w.size()
              << " remap_u16_bytes=" << 2*f.map.size()
              << " bsum_two_tables_bytes=" << 2*f.bsum.size()
              << " shared_fp32_wscale_bytes=" << 4*f.sw.size()
              << " fixture_A_and_A_metadata_bytes=" << f.a.size()+2*f.asum.size()+4*f.sa.size()
              << "\n";
    auto run = [&](const char* name, const Vec<Source>& src) {
        int slots = int(src.size());
        Vec<Row> buckets[2];
        for (int s = 0; s < slots; ++s) {
            require(src[s].row >= 0 && src[s].row < f.m, "Source outside fixture");
            buckets[src[s].mod].push_back({src[s].row,s});
        }
        Vec<Row> ordered = buckets[0];
        append(ordered,buckets[1]);
        Device<Row> rows(ordered.size());
        rows.upload(ordered);
        Device<int32_t> raw(f.g*slots*f.n), centered(raw.count);
        Device<float> out(slots*f.n);
        // Sentinels expose unwritten outputs even if previous launches reused the same address.
        check(cudaMemset(raw.ptr, 0xff, raw.count*sizeof(int32_t)));
        check(cudaMemset(centered.ptr, 0x7f, centered.count*sizeof(int32_t)));
        check(cudaMemset(out.ptr, 0xff, out.count*sizeof(float)));
        for (int mod = 0; mod < 2; ++mod) {
            int count = int(buckets[mod].size());
            if (!count) continue;
            dim3 grid((f.n+7)/8,(count+15)/16);
            const Row* part = rows.ptr + (mod ? buckets[0].size() : 0);
            if (mod)
                projection<true><<<grid,32>>>(da.ptr, shared_w, map.ptr, asum.ptr, bsum.ptr,
                    sa.ptr, sw.ptr, part, count, f.m, f.n, f.g, slots, raw.ptr, centered.ptr, out.ptr);
            else
                projection<false><<<grid,32>>>(da.ptr, shared_w, map.ptr, asum.ptr, bsum.ptr,
                    sa.ptr, sw.ptr, part, count, f.m, f.n, f.g, slots, raw.ptr, centered.ptr, out.ptr);
            check(cudaGetLastError());
        }
        auto got_raw = raw.download(), got_c = centered.download();
        auto got = out.download();
        require(dw.ptr == shared_w && dw.download() == f.w, "Shared W pointer or bytes changed");
        Error fp64, sorted, canonical, between;
        for (int s = 0; s < slots; ++s) {
            const Source source = src[s];
            const Gold& ref = f.gold[source.mod];
            for (int col = 0; col < f.n; ++col) {
                int dst = s*f.n+col, in = source.row*f.n+col;
                for (int g = 0; g < f.g; ++g) {
                    int dstg = g*slots*f.n + dst, ing = g*f.m*f.n + in;
                    if (got_raw[dstg] != ref.raw[ing] || got_c[dstg] != ref.centered[ing]) {
                        throw std::runtime_error(std::string(name) + " integer mismatch slot=" +
                            std::to_string(s) + " g=" + std::to_string(g) + " col=" + std::to_string(col));
                    }
                }
                fp64.add(got[dst], ref.scaled[in]);
                sorted.add(got[dst], ref.sorted[in]); canonical.add(got[dst], ref.canonical[in]);
                between.add(ref.sorted[in],ref.canonical[in]);
                // A scale-aware bound remains meaningful for sums near cancellation.
                double magnitude = 0;
                for (int g = 0; g < f.g; ++g)
                    magnitude += std::abs(double(ref.centered[g*f.m*f.n + in]) *
                        f.sa[(source.mod*f.g+g)*f.m+source.row] * f.sw[col]);
                require(std::abs(got[dst]-ref.scaled[in]) <= 2e-7*(f.g+2)*magnitude + 1e-12,
                        "Float group-scale accumulation mismatch");
            }
        }
        std::cout << name << " cells=" << slots*f.n << " raw_and_centered_exact_groups="
                  << slots*f.n*f.g << " debug_partial_bytes=" << 8*raw.count
                  << " output_bytes=" << 4*out.count << " row_route_bytes=" << sizeof(Row)*rows.count
                  << " max_abs_FP64=" << fp64.max_abs << " rel_L2_FP64=" << fp64.relative()
                  << " rel_L2_sorted_BF16=" << sorted.relative() << " rel_L2_canonical_BF16="
                  << canonical.relative() << " sorted_vs_canonical_BF16=" << between.relative() << "\n";
        return got;
    };
    Vec<Source> t, i, mixed;
    for (int row = 0; row < f.m; ++row) {
        t.push_back({0,row}); i.push_back({1,row});
        mixed.push_back({0,row}); mixed.push_back({1,f.m-1-row});
    }
    auto first = run("text", t);
    run("image", i);
    auto again = run("text_again", t);
    require(std::memcmp(first.data(), again.data(), first.size()*sizeof(float)) == 0, "Text changed");
    run("mixed_interleaved", mixed);
    run("text_m1", {{0,0}});
    run("image_m1", {{1,0}});
    std::cout << "tracked_explicit_cuda_malloc_peak_bytes=" << tracked_requested_peak
              << " excludes_driver_context_and_untracked_external_jobs=1\n";
}

int main(int argc, char** argv) {
    try {
        require(argc == 3, "Usage: check_shared real.bin edge.bin");
        verify(argv[1], false);
        verify(argv[2], true); // previous fixture's allocations have all gone out of scope
        std::cout << "PASS real and synthetic shared-W checks\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
