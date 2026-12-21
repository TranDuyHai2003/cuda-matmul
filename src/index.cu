#include <cstdio>

__global__ void showIndex(int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x; // chỉ số toàn cục

    if (i < n) // thread thừa (i >= n) không làm gì
    {
        printf("block %d, thread %d -> i = %d\n", blockIdx.x, threadIdx.x, i);
    }
}

int main()
{
    int n = 10;      // số phần tử của mảng
    int threads = 4; // số thread mỗi block
    int blocks = (n + threads - 1) / threads; // làm tròn lên
    printf("n = %d: %d block x %d thread = %d thread\n", n, blocks, threads, blocks * threads);
    showIndex<<<blocks, threads>>>(n);
    cudaDeviceSynchronize();
}
