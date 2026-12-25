#include <cstdio>
#include <cstdlib>
#include <vector>

// Kiểm tra lỗi của một lời gọi CUDA: có lỗi thì in lỗi, tên file, số dòng rồi thoát
#define CUDA_CHECK(call)                                          \
    do                                                            \
    {                                                             \
        cudaError_t err = (call);                                 \
        if (err != cudaSuccess)                                   \
        {                                                         \
            fprintf(stderr, "Lỗi CUDA: %s (%s:%d)\n",             \
                    cudaGetErrorString(err), __FILE__, __LINE__); \
            exit(1);                                              \
        }                                                         \
    } while (0)

__global__ void vecAdd(const float *a, const float *b, float *c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x; // chỉ số toàn cục
    if (i < n)                                     // thread thừa không đụng vào mảng
        c[i] = a[i] + b[i];
}

int main()
{
    int n = 1000000;
    size_t bytes = n * sizeof(float);

    // Dữ liệu trên CPU (host). h_a.data() là con trỏ tới phần tử đầu tiên.
    std::vector<float> h_a(n), h_b(n), h_c(n);
    for (int i = 0; i < n; i++)
    {
        h_a[i] = i;
        h_b[i] = 2.0f * i;
    }

    float *d_a, *d_b, *d_c;
    // 1. Cấp phát 3 mảng trên GPU
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    // 2. Chép a, b từ CPU sang GPU
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    // 3. Chạy kernel, kiểm tra lỗi khi gọi rồi lỗi khi chạy
    vecAdd<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 4. Chép kết quả về CPU
    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    // Đối chiếu với kết quả tính trên CPU
    int wrong = 0;
    for (int i = 0; i < n; i++)
    {
        if (h_c[i] != h_a[i] + h_b[i])
            wrong++;
    }
    printf("n = %d: %d block x %d thread, sai %d phần tử\n", n, blocks, threads, wrong);

    // 5. Giải phóng bộ nhớ GPU
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
}
