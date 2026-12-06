import numpy as np
import time
import torch

def calculate_cpu(H,Y):
    A = np.einsum("tak,taj->tkj", H, H)
    b = np.einsum("tak,ta->tk", H, Y)
    result = np.linalg.solve(A, b[..., None])[..., 0]
    return result

def calculate_gpu(H,Y):
    A = torch.einsum("tak,taj->tkj", H, H)
    b = torch.einsum("tak,ta->tk", H, Y)
    result = torch.linalg.solve(A, b[..., None])[..., 0]
    return result

def sream(Hp,Yp,liu,kuai,streams):
    t = Hp.shape[0]
    a = Hp.shape[2]
    out = torch.empty(t,a, device="cuda", dtype=torch.float64)
    size = t//kuai
    for k in range(kuai):
        with torch.cuda.stream(streams[k % liu]):
            i = k * size
            if k == kuai - 1:
                j=t
            else: 
                j=(k + 1) * size
            Y_gpu = Yp[i:j].cuda(non_blocking=True)
            H_gpu = Hp[i:j].cuda(non_blocking=True)
            out[i:j] = calculate_gpu(H_gpu, Y_gpu)
    return out


def onetime(ant):
    t = 40000          #时刻数
    k = 4              #用户数
    xinhao    = 1.0    #信号强度
    ganrao  = 0.1      #干扰强度
    shuaijian = 0.5    #衰减强度
    liu = 4            #cuda流条数
    kuai = 4           #cuda流块数
    rng = np.random.default_rng(28)

    H_cpu = rng.normal(0, shuaijian, (t,ant,k))
    X_cpu = rng.choice([-1, 1], (t,k))
    N_cpu = rng.normal(0, ganrao, (t,ant,))
    Y_cpu = np.einsum("tak,tk->ta", H_cpu, X_cpu) + N_cpu

    H_gpu = torch.randn((t, ant, k), device="cuda", dtype=torch.float32) * shuaijian
    X_gpu = torch.randint(0, 2, (t, k), device="cuda").float() * 2 - 1
    N_gpu = torch.randn((t, ant), device="cuda", dtype=torch.float32) * ganrao
    Y_gpu = torch.einsum("tak,tk->ta", H_gpu, X_gpu) + N_gpu
#############################################cpu部分

    for _ in range(3):
        calculate_cpu(H_cpu,Y_cpu)
    tz_cpu = []
    for _ in range(20):
        t0_cpu = time.perf_counter()
        result = calculate_cpu(H_cpu,Y_cpu)
        tz_cpu.append( (time.perf_counter() - t0_cpu) * 1000 )
    t_cpu = float(np.median(tz_cpu))
      
##########################################gpu部分

    for _ in range(3):
        calculate_gpu(H_gpu,Y_gpu)
    torch.cuda.synchronize()

    tz_gpu = []
    for _ in range(20):
        torch.cuda.synchronize()
        t0_gpu = time.perf_counter()
        result_gpu = calculate_gpu(H_gpu,Y_gpu)
        torch.cuda.synchronize()
        tz_gpu.append( (time.perf_counter() - t0_gpu) * 1000 )
    t_gpu = float(np.median(tz_gpu))

    return np.array([
            round(t_cpu,5),
            round(t_gpu,5),
            round(t_cpu/t_gpu,5)
        ])

if __name__ == "__main__":
    for i in (16,32,64,128):
        arr = onetime(i)
        print(f"天线数为{i}时")
        print("CPU 时间:", arr[0])
        print("GPU 时间:", arr[1])
        print("速度比:", arr[2])