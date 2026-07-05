# CUDA 与 Triton 算子实验

这个仓库整理了 CUDA C++ 和 Triton 算子编程的学习代码，重点放在矩阵乘法、常见深度学习算子、FlashAttention，以及这些算子背后的性能优化方法。

## 目录结构

```text
01-cuda-programming/      CUDA C++ 核心实验
02-triton-programming/    Triton 算子实验
assets/performance/       性能图
docker/                   Dockerfile 和容器启动脚本
```

## Docker 环境

推荐使用 Docker 跑这个项目，避免 CUDA、TensorRT、PyTorch、Triton 版本不一致。

基础镜像：

```text
nvcr.io/nvidia/tensorrt:24.10-py3
```

主要组件：

| 组件 | 用途 |
| --- | --- |
| CUDA 12.6 | CUDA C++ 编译和 GPU runtime。 |
| TensorRT 10.x | 来自 NVIDIA TensorRT 镜像，保留推理实验环境。 |
| PyTorch CUDA 12.6 wheel | Triton 算子的 correctness reference 和 benchmark baseline。 |
| Triton | 编写 Python 侧 GPU kernel。 |
| OpenCV | CUDA 图像预处理实验。 |
| CMake / build-essential | 编译 CUDA C++ 示例。 |
| matplotlib / pandas | 保存 benchmark CSV 和性能图。 |

宿主机需要提前安装：

```text
NVIDIA Driver
Docker
NVIDIA Container Toolkit
```

构建镜像：

```bash
cd cuda-triton-kernels-lab
./docker/scripts/build-docker.sh
```

启动持久化容器：

```bash
./docker/scripts/run-docker.sh
```

进入容器：

```bash
docker exec -it cuda-triton-kernels-lab-trt24.10 bash
```

验证环境：

```bash
python3 -c "import torch, triton; print(torch.__version__); print(triton.__version__); print(torch.cuda.is_available())"
nvcc --version
```

## CUDA 部分

| 路径 | 内容 | 重点 |
| --- | --- | --- |
| `1-matmul-basic` | 基础矩阵乘法 | 一个线程计算一个输出元素，直接从 global memory 读取。 |
| `2-matmul-shared-memory` | shared memory 矩阵乘法 | 将 A/B 分块搬到 shared memory，减少 global memory 访问。 |
| `3-bank-conflict` | bank conflict 与 padding | 对比 shared memory 访问冲突，以及通过 padding 减少冲突。 |
| `4-bilinear-interpolation` | 双线性插值预处理 | 图像 resize 的 CUDA 实现。 |
| `5-affine-transformation` | 仿射变换预处理 | 常见推理前处理中的 affine transform。 |


## Triton 部分

Triton 部分按算子逐步推进：

| 路径 | 算子 | 重点 |
| --- | --- | --- |
| `01-vector-add` | Vector Add | program id、mask、基础 bandwidth benchmark。 |
| `02-fused-softmax` | Fused Softmax | 一行一个 program，整行进 SRAM，减少中间张量写回。 |
| `03-matmul` | Matmul | row-major tiling、grouped program ordering、autotune。 |
| `04-dropout` | Dropout | `tl.rand`、mask、inverted dropout scaling。 |
| `05-layernorm` | LayerNorm | forward/backward、保存 mean/rstd、atomic-add 梯度版本。 |
| `06-flashattention` | FlashAttention | online softmax、causal mask、SDPA 对比、优化版 forward kernel。 |

## 性能图

Vector Add:

![Vector add bandwidth](assets/performance/vector-add-bandwidth.png)

Fused Softmax:

![Softmax bandwidth](assets/performance/softmax-bandwidth.png)

Triton Matmul:

![Matmul performance](assets/performance/matmul-performance.png)

Dropout:

![Dropout bandwidth](assets/performance/dropout-bandwidth.png)

LayerNorm Forward:

![LayerNorm forward bandwidth](assets/performance/layernorm-forward-bandwidth.png)

FlashAttention Forward:

![FlashAttention forward](assets/performance/flash-attention-forward.png)


## FlashAttention Forward 对比

下面是 `batch=2`、`heads=4`、`head_dim=64` 下的一组结果：

| 模式 | seq_len | SDPA TFLOPS | Triton 原始版 TFLOPS | Triton 优化版 TFLOPS |
| --- | ---: | ---: | ---: | ---: |
| causal | 128 | 1.58 | 1.89 | 2.16 |
| causal | 512 | 5.81 | 5.18 | 9.28 |
| causal | 1024 | 13.06 | 7.29 | 14.97 |
| causal | 2048 | 16.81 | 7.77 | 18.06 |
| non-causal | 128 | 3.11 | 3.82 | 4.28 |
| non-causal | 512 | 11.90 | 11.07 | 15.26 |
| non-causal | 1024 | 17.72 | 14.63 | 20.65 |
| non-causal | 2048 | 22.52 | 15.61 | 23.13 |

优化版相对原始 Triton forward kernel 的最大加速：

| 模式 | 最大加速 |
| --- | ---: |
| causal | `2.32x`，`seq_len=2048` |
| non-causal | `1.48x`，`seq_len=2048` |

## 优化技巧

### 通用原则

- 每个算子都要先做 correctness test，再谈性能优化。
- 不要默认 tensor 一定连续，写 kernel 时要理解 stride。
- tail block 和越界访问用 mask 保护。
- benchmark 前要 warmup；Triton 第一次运行通常包含 JIT 编译和 autotune。

### 访存与 tiling

- global memory 访问昂贵，能复用的数据尽量搬进 shared memory/SRAM。
- matmul 要围绕 M/N/K 做 tiling，让 A/B tile 在进入下一段 K 前尽量复用。
- program ordering 会影响 L2/SRAM 命中率。Triton matmul 里的 grouped ordering 就是为了让相邻 tile 更容易复用数据。
- shared memory 访问要注意 bank conflict，必要时用 padding 改善访问模式。
- tile size 会影响 occupancy、register pressure、shared memory 使用量和访存模式，需要结合 benchmark 调整。

### 精度

- reduction、dot、LayerNorm 这类累加较多的操作，通常用 fp32 accumulator。
- 输入用 fp16/bf16 可以更容易走 tensor core，但累加最好保留 fp32。
- 测试容差 `atol/rtol` 要结合 dtype 和累加深度设置；fp16 matmul/attention 的误差会比简单 elementwise 算子大。

### Triton 细节

- `tl.arange` 生成一个 program 内的 offset 向量，再结合 stride 做多维指针计算。
- `tl.constexpr` 是编译期 meta-parameter，常用于 block size、num warps、是否 causal 等。
- `@triton.autotune` 可以对不同 tile/warp/stage 配置做自动调优，并按 shape key 缓存结果。
- `tl.exp2(x * log2(e))` 可以替代 `tl.exp(x)`，在 GPU 上通常更快。
- matmul/attention 中可以直接按 `K^T` 形状加载 K，避免 kernel 内部额外 transpose。
- causal attention 不应该只是“算完未来 token 再 mask”，更好的做法是直接跳过未来 K/V block。
- atomic add 适合教学和简单实现，但如果很多 program 同时写同一输出，通常要考虑分块归约或 intermediate buffer。

### 算子经验

- Softmax：先减 row max，避免指数溢出。
- FlashAttention：使用 online softmax，维护 running `m`、`l`、`acc`，避免 materialize 完整 attention matrix。
- LayerNorm forward：保存 `mean` 和 `rstd`，backward 可以复用。
- LayerNorm backward 关键公式：

```text
dx = rstd * (dy * weight - x_hat * mean(x_hat * dy * weight) - mean(dy * weight))
```

- Dense matmul 的 FLOP 通常按 `2 * M * N * K` 估算。
- Causal attention 只有下三角有效 query-key pair，FLOP 口径大约是 non-causal 的一半。
