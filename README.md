# CUDA Matrix Multiplication

Learning project: CUDA kernels from scratch, working toward a naive and a tiled (shared memory) matrix multiplication, compared with cuBLAS.

Environment: RTX 3050 Laptop GPU (sm_86, 16 SMs, 4 GB), driver 580, CUDA 13.0.

```bash
mkdir -p build
nvcc -arch=sm_86 src/hello.cu -o build/hello && ./build/hello
```

| File | What it shows |
| :--- | :--- |
| `src/hello.cu` | First kernel: blocks, threads, no ordering between blocks |
| `src/warps.cu` | How a 40-thread block is split into 32-thread warps |
| `src/index.cu` | Global thread index, block count rounded up, bounds check |
