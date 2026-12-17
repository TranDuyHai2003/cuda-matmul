// Ngày 071+072: xem phần cứng chia block thành warp thế nào
#include <cstdio>

constexpr int WARP = 32;

__global__ void showWarps()
{
    int warp = threadIdx.x / WARP;
    int lane = threadIdx.x % WARP;

    if (lane == 0) // chỉ thread đầu tiên của mỗi warp
        printf("block %d, warp %d, bắt đầu từ thread %d (lane %d)\n",
               blockIdx.x, warp, threadIdx.x, lane);
}

int main()
{
    showWarps<<<2, 40>>>();
    cudaDeviceSynchronize();
}
