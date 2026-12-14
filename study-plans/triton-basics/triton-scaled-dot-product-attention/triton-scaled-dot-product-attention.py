
import torch
import triton
import triton.language as tl


@triton.jit
def matmul_qk_kernel(
    Q_ptr, K_ptr, S_ptr,
    N, D, scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_M
    col = tl.program_id(1) * BLOCK_N

    offs_n = col + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q = tl.load(
        Q_ptr + row * D + offs_d,
        offs_d < D,
        other=0
    )

    k = tl.load(
        K_ptr + offs_n[:, None] * D + offs_d[None, :],
        (offs_n[:, None] < N) & (offs_d[None, :] < D),
        other=0
    )

    scores = tl.sum(k * q[None, :], axis=1) * scale

    tl.store(
        S_ptr + row * N + offs_n,
        scores,
        offs_n < N
    )


@triton.jit
def softmax_rows_kernel(
    S_ptr, N, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)

    x = tl.load(
        S_ptr + row * N + offs,
        offs < N,
        other=float("-inf")
    )

    x_max = tl.max(x, axis=0)
    numerator = tl.exp(x - x_max)

    numerator = tl.where(offs < N, numerator, 0.0)
    denominator = tl.sum(numerator, axis=0)

    result = numerator / denominator

    tl.store(
        S_ptr + row * N + offs,
        result,
        offs < N
    )


@triton.jit
def matmul_av_kernel(
    S_ptr, V_ptr, out_ptr,
    N, D,
    BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_M

    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for start_n in range(0, N, BLOCK_N):
        cols = start_n + offs_n

        probs = tl.load(
            S_ptr + row * N + cols,
            cols < N,
            other=0.0
        )

        values = tl.load(
            V_ptr + cols[:, None] * D + offs_d[None, :],
            (cols[:, None] < N) & (offs_d[None, :] < D),
            other=0.0
        )

        acc += tl.sum(probs[:, None] * values, axis=0)

    tl.store(
        out_ptr + row * D + offs_d,
        acc,
        offs_d < D
    )


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, out: torch.Tensor) -> None:
    """Launch the three-stage attention: QK^T -> softmax -> @V."""
    N, D = Q.shape
    scale = 1.0 / (D ** 0.5)
    S = torch.empty((N, N), device=Q.device, dtype=torch.float32)

    BLOCK_M = 1
    BLOCK_N = 16
    BLOCK_D = 1

    while BLOCK_D < D:
        BLOCK_D *= 2

    BLOCK_N_PADDED = 1
    while BLOCK_N_PADDED < N:
        BLOCK_N_PADDED *= 2

    grid_qk = (
        (N + BLOCK_M - 1) // BLOCK_M,
        (N + BLOCK_N - 1) // BLOCK_N
    )

    matmul_qk_kernel[grid_qk](
        Q, K, S, N, D, scale,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
    )

    softmax_rows_kernel[(N,)](
        S, N, BLOCK_N=BLOCK_N_PADDED
    )

    grid_av = ((N + BLOCK_M - 1) // BLOCK_M,)

    matmul_av_kernel[grid_av](
        S, V, out, N, D,
        BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
    )
