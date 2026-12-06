# -*- coding: utf-8 -*-
"""
breakdown.py —— 一次运行，量出两种加速比
  ① 端到端加速比 = CPU 总时间 / GPU 总时间（含传输、含求解）
  ② 矩阵部分加速比 = (CPU 算 A + CPU 算 b) / (GPU 算 A + GPU 算 b)（都不含求解）

用法：改下面 T / K / 天线列表，然后
  D:\\卫星信号加速\\.venv\\Scripts\\python.exe D:\\speedup\\breakdown.py
"""
import numpy as np
import torch
import time

# ============ 试验参数（只改这里）============
T    = 40000          # 时刻数
K    = 16             # 用户数
ANS  = (16, 32, 64, 128)   # 天线数列表
LIU  = 4              # CUDA 流条数
KUAI = 4              # 分块数
WARM = 3              # 预热次数
REP  = 10             # 计时重复次数
# ===========================================


def median_ms(fn, rep=REP, warm=WARM):
    """跑 warm 次预热，再跑 rep 次取中位数（毫秒）"""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(rep):
        torch.cuda.synchronize()          # 等之前的活干完
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()          # 等这次的活干完
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def make_data(ant):
    rng = np.random.default_rng(28)
    H = rng.normal(0, 0.5, (T, ant, K)).astype(np.float32)
    X = rng.choice([-1, 1], (T, K)).astype(np.float32)
    N = rng.normal(0, 0.1, (T, ant)).astype(np.float32)
    Y = np.einsum("tak,tk->ta", H, X, optimize=True) + N
    return H, Y


def main():
    print(f"配置：T={T}, K={K}, 流={LIU}, 块={KUAI}, 预热={WARM}, 重复={REP}\n")
    head = (f"{'天线':>4} {'H_MB':>6} | {'CPU_A':>7} {'CPU_b':>7} {'CPU_解':>7} {'CPU总':>7} | "
            f"{'传输':>6} {'GPU_A':>6} {'GPU_b':>6} {'GPU_解':>6} {'GPU总':>7} | "
            f"{'矩阵比':>7} {'端到端比':>8}")
    print(head)
    print("-" * len(head))

    result = []
    for ant in ANS:
        H, Y = make_data(ant)

        # ---------- CPU 三段 ----------
        pA = np.einsum_path("tak,taj->tkj", H, H, optimize="greedy")[0]
        pb = np.einsum_path("tak,ta->tk", H, Y, optimize="greedy")[0]
        A_cpu = np.einsum("tak,taj->tkj", H, H, optimize=pA)
        b_cpu = np.einsum("tak,ta->tk", H, Y, optimize=pb)

        tA_c  = median_ms(lambda: np.einsum("tak,taj->tkj", H, H, optimize=pA), rep=5)
        tb_c  = median_ms(lambda: np.einsum("tak,ta->tk", H, Y, optimize=pb), rep=5)
        tsv_c = median_ms(lambda: np.linalg.solve(A_cpu, b_cpu[..., None]), rep=5)
        t_cpu = tA_c + tb_c + tsv_c

        # ---------- GPU：把数据切成 4 块，先全部搬进显存 ----------
        Hp = torch.from_numpy(H).pin_memory()
        Yp = torch.from_numpy(Y).pin_memory()
        blocks = []
        for q in range(KUAI):
            i = q * T // KUAI
            j = T if q == KUAI - 1 else (q + 1) * T // KUAI
            blocks.append((Hp[i:j].cuda(non_blocking=True), Yp[i:j].cuda(non_blocking=True)))

        # 传输（只搬不算）
        def only_transfer():
            for q in range(KUAI):
                i = q * T // KUAI
                j = T if q == KUAI - 1 else (q + 1) * T // KUAI
                Hp[i:j].cuda(non_blocking=True)
                Yp[i:j].cuda(non_blocking=True)
        t_trans = median_ms(only_transfer)

        # GPU 三段（数据已在显存）
        def gpu_A():
            for hg, _ in blocks:
                torch.einsum("tak,taj->tkj", hg, hg)
        def gpu_b():
            for hg, yg in blocks:
                torch.einsum("tak,ta->tk", hg, yg)
        def gpu_solve():
            for hg, yg in blocks:
                A_ = torch.einsum("tak,taj->tkj", hg, hg)
                b_ = torch.einsum("tak,ta->tk", hg, yg)
                torch.linalg.solve(A_, b_[..., None])

        tA_g  = median_ms(gpu_A, rep=5)
        tb_g  = median_ms(gpu_b, rep=5)
        tsv_g = median_ms(gpu_solve, rep=5) - tA_g - tb_g   # solve 只能"总体减"

        # 全流程（流水线：传输 + 计算重叠）
        streams = [torch.cuda.Stream() for _ in range(LIU)]
        def full():
            out = torch.empty(T, K, device="cuda", dtype=torch.float32)
            size = T // KUAI
            for q in range(KUAI):
                with torch.cuda.stream(streams[q % LIU]):
                    i = q * size
                    j = T if q == KUAI - 1 else (q + 1) * size
                    hg = Hp[i:j].cuda(non_blocking=True)
                    yg = Yp[i:j].cuda(non_blocking=True)
                    out[i:j] = torch.linalg.solve(
                        torch.einsum("tak,taj->tkj", hg, hg),
                        torch.einsum("tak,ta->tk", hg, yg)[..., None])[..., 0]
            return out
        t_gpu = median_ms(full)

        # ---------- 两种加速比 ----------
        ratio_mat = (tA_c + tb_c) / (tA_g + tb_g)   # 矩阵部分：两边都不含求解
        ratio_end = t_cpu / t_gpu                   # 端到端：两边都含

        print(f"{ant:>4} {H.nbytes/1e6:>6.1f} | {tA_c:>7.2f} {tb_c:>7.2f} {tsv_c:>7.2f} {t_cpu:>7.2f} | "
              f"{t_trans:>6.2f} {tA_g:>6.2f} {tb_g:>6.2f} {tsv_g:>6.2f} {t_gpu:>7.2f} | "
              f"{ratio_mat:>6.2f}x {ratio_end:>7.2f}x")
        result.append((ant, tA_c, tb_c, tsv_c, t_cpu, t_trans, tA_g, tb_g, tsv_g, t_gpu, ratio_mat, ratio_end))

    # ---------- 汇总 ----------
    print("\n结论")
    print(f"  矩阵部分加速比（不含求解）：{min(r[10] for r in result):.2f} ~ {max(r[10] for r in result):.2f} x")
    print(f"  端到端加速比（含求解+传输）：{min(r[11] for r in result):.2f} ~ {max(r[11] for r in result):.2f} x")


if __name__ == "__main__":
    main()
