#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::fprintf(stderr, "cuda error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(err));                   \
            return 1;                                                          \
        }                                                                      \
    } while (0)

__global__ void peer_bar1_read_kernel(const float4 * __restrict__ peer_src,
                                      float4 * __restrict__ local_dst,
                                      size_t n_vec4) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_vec4; i += stride) {
        local_dst[i] = peer_src[i];
    }
}

int main() {
    int ndev = 0;
    CHECK_CUDA(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::fprintf(stderr, "need >=2 visible v100 gpus (found %d)\n", ndev);
        return 2;
    }

    cudaDeviceProp p0{}, p1{};
    CHECK_CUDA(cudaGetDeviceProperties(&p0, 0));
    CHECK_CUDA(cudaGetDeviceProperties(&p1, 1));

    int can01 = 0, can10 = 0;
    CHECK_CUDA(cudaDeviceCanAccessPeer(&can01, 0, 1));
    CHECK_CUDA(cudaDeviceCanAccessPeer(&can10, 1, 0));

    if (!can01 || !can10) {
        std::printf("{\"p2p_capable\": false, \"gpu0\": \"%s\", \"gpu1\": \"%s\"}\n", p0.name, p1.name);
        return 3;
    }

    CHECK_CUDA(cudaSetDevice(0));
    cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
    if (e0 != cudaErrorPeerAccessAlreadyEnabled) CHECK_CUDA(e0);
    CHECK_CUDA(cudaSetDevice(1));
    cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
    if (e1 != cudaErrorPeerAccessAlreadyEnabled) CHECK_CUDA(e1);

    const size_t nbytes = 64ULL * 1024ULL * 1024ULL; // 64 MiB
    void *d0 = nullptr, *d1 = nullptr, *h_pin = nullptr;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaMalloc(&d0, nbytes));
    CHECK_CUDA(cudaMemset(d0, 0x3F, nbytes));
    CHECK_CUDA(cudaHostAlloc(&h_pin, nbytes, cudaHostAllocPortable));

    CHECK_CUDA(cudaSetDevice(1));
    CHECK_CUDA(cudaMalloc(&d1, nbytes));
    CHECK_CUDA(cudaMemset(d1, 0, nbytes));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    // Warmup
    CHECK_CUDA(cudaMemcpyPeerAsync(d1, 1, d0, 0, nbytes, 0));
    CHECK_CUDA(cudaDeviceSynchronize());

    const int iters = 16;
    CHECK_CUDA(cudaEventRecord(ev0, 0));
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaMemcpyPeerAsync(d1, 1, d0, 0, nbytes, 0));
    }
    CHECK_CUDA(cudaEventRecord(ev1, 0));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_peer = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_peer, ev0, ev1));
    double gbs_peer = (double(nbytes) * iters / 1e9) / (ms_peer / 1e3);

    // Direct SM BAR1 peer-read kernel (same mechanism as llama.cpp allreduce.cu)
    CHECK_CUDA(cudaSetDevice(1));
    cudaEvent_t kev0, kev1;
    CHECK_CUDA(cudaEventCreate(&kev0));
    CHECK_CUDA(cudaEventCreate(&kev1));
    size_t n_vec4 = nbytes / sizeof(float4);
    peer_bar1_read_kernel<<<160, 256>>>((const float4 *)d0, (float4 *)d1, n_vec4);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(kev0, 0));
    for (int i = 0; i < iters; ++i) {
        peer_bar1_read_kernel<<<160, 256>>>((const float4 *)d0, (float4 *)d1, n_vec4);
    }
    CHECK_CUDA(cudaEventRecord(kev1, 0));
    CHECK_CUDA(cudaEventSynchronize(kev1));
    float ms_bar1 = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_bar1, kev0, kev1));
    double gbs_bar1 = (double(nbytes) * iters / 1e9) / (ms_bar1 / 1e3);

    // Small 32 KB single-token Tensor-Parallel AllReduce hop latency
    CHECK_CUDA(cudaSetDevice(0));
    const size_t small_bytes = 32768;
    const int lat_iters = 500;
    CHECK_CUDA(cudaEventRecord(ev0, 0));
    for (int i = 0; i < lat_iters; ++i) {
        CHECK_CUDA(cudaMemcpyPeerAsync(d1, 1, d0, 0, small_bytes, 0));
    }
    CHECK_CUDA(cudaEventRecord(ev1, 0));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_lat = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_lat, ev0, ev1));
    double us_hop = (double(ms_lat) * 1000.0) / lat_iters;

    // Host-pinned DDR4/DDR5 -> V100 H2D bandwidth
    CHECK_CUDA(cudaEventRecord(ev0, 0));
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaMemcpyAsync(d0, h_pin, nbytes, cudaMemcpyHostToDevice, 0));
    }
    CHECK_CUDA(cudaEventRecord(ev1, 0));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_h2d = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_h2d, ev0, ev1));
    double gbs_h2d = (double(nbytes) * iters / 1e9) / (ms_h2d / 1e3);

    std::printf(
        "{\"p2p_capable\": true, \"peer_memcpy_gbs\": %.2f, \"sm_bar1_read_gbs\": %.2f, "
        "\"hop_32kb_us\": %.2f, \"pinned_h2d_gbs\": %.2f}\n",
        gbs_peer, gbs_bar1, us_hop, gbs_h2d);

    cudaFreeHost(h_pin);
    cudaSetDevice(0); cudaFree(d0);
    cudaSetDevice(1); cudaFree(d1);
    return 0;
}
