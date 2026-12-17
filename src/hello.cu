// Ngày 071+072: kernel CUDA đầu tiên
#include <cstdio>

// Chạy trên GPU: mỗi thread gọi hàm này một lần
__global__ void hello()
{
    printf("block %d, thread %d\n", blockIdx.x, threadIdx.x);
}

// Chạy trên CPU
int main()
{
    hello<<<2, 4>>>();       // 2 block, mỗi block 4 thread
    cudaDeviceSynchronize(); // CPU chờ GPU làm xong
    printf("main xong\n");
}
