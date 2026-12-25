# CUDA Matrix Multiplication

Learning project: CUDA kernels from scratch, working toward a naive and a tiled (shared memory) matrix multiplication, compared with cuBLAS.

Environment: RTX 3050 Laptop GPU (sm_86, 16 SMs, 4 GB), driver 580, CUDA 13.0.

```bash
mkdir -p build
nvcc -arch=sm_86 src/hello.cu -o build/hello && ./build/hello

# memory checks (needs -lineinfo for line numbers)
nvcc -arch=sm_86 -lineinfo src/vec_add.cu -o build/vec_add && compute-sanitizer ./build/vec_add
```

| File | What it shows |
| :--- | :--- |
| `src/hello.cu` | First kernel: blocks, threads, no ordering between blocks |
| `src/warps.cu` | How a 40-thread block is split into 32-thread warps |
| `src/index.cu` | Global thread index, block count rounded up, bounds check |
| `src/vec_add.cu` | Vector add: GPU memory, host/device copies, `CUDA_CHECK`, check against CPU |
