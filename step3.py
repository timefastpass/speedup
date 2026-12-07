import numpy as np
import time
import torch

def calculate_cpu(H,Y,path_A,path_b,times,mode):
    tz_cpu = []
    for _ in range(times):
        t0_cpu = time.perf_counter()
        A = np.einsum("tak,taj->tkj", H, H, optimize=path_A)
        b = np.einsum("tak,ta->tk", H, Y, optimize=path_b)
        t_trans = time.perf_counter()
        if mode != 1: 
            result = np.linalg.solve(A, b[..., None])[..., 0]
        t_all = time.perf_counter()
        if mode == 0:
            tz_cpu.append((t_all-t0_cpu)*1000)
        if mode == 1:
            tz_cpu.append((t_trans-t0_cpu)*1000)
        if mode == 2:
            tz_cpu.append((t_all-t_trans)*1000)
    t_cpu = float(np.min(tz_cpu))
    return  t_cpu

def sream(Hp,Yp,liu,kuai,streams,times,mode): 
    tz_gpu = []
    t = Hp.shape[0]
    size = t//kuai
    for _ in range(times):
        torch.cuda.synchronize() 
        t0_gpu = time.perf_counter()
        for k in range(kuai):
            with torch.cuda.stream(streams[k % liu]):
                i = k * size
                if k == kuai - 1:
                    j=t
                else: 
                    j=(k + 1) * size
                if mode == 0 or mode == 3:
                    Y_gpu = Yp[i:j].cuda(non_blocking=True)
                    H_gpu = Hp[i:j].cuda(non_blocking=True)
                else:
                    H_gpu = Hp[i:j]
                    Y_gpu = Yp[i:j]
                if mode == 3:
                    continue
                if mode == 2:
                    result = torch.linalg.solve(H_gpu, Y_gpu[..., None])[..., 0]
                    continue
                A = torch.einsum("tak,taj->tkj", H_gpu, H_gpu)
                b = torch.einsum("tak,ta->tk", H_gpu, Y_gpu)
                if mode !=1:
                    result = torch.linalg.solve(A, b[..., None])[..., 0]  
                if k == kuai-1:
                    t_trans = time.perf_counter()                 
        torch.cuda.synchronize()
        t_all = time.perf_counter()
        tz_gpu.append((t_all-t0_gpu)*1000)
    t_gpu = float(np.min(tz_gpu))
    return  t_gpu




def onetime(ant):
    t = 20000          #时刻数
    k = 16             #用户数
    xinhao    = 1.0    #信号强度
    ganrao  = 0.1      #干扰强度
    shuaijian = 0.5    #衰减强度
    liu = 4            #cuda流条数
    kuai = 4           #cuda流块数
    rng = np.random.default_rng(1919810)

    H = rng.normal(0, shuaijian, (t,ant,k)).astype(np.float32)
    X = rng.choice([-1, 1], (t,k)).astype(np.float32)
    N = rng.normal(0, ganrao, (t,ant,)).astype(np.float32)
    Y = np.einsum("tak,tk->ta", H, X) + N

#############################################cpu部分
    path_A = np.einsum_path("tak,taj->tkj", H, H, optimize="greedy")[0]
    path_b = np.einsum_path("tak,ta->tk", H, Y, optimize="greedy")[0]

    calculate_cpu(H,Y,path_A,path_b,3,0)

    t_cpu = calculate_cpu(H,Y,path_A,path_b,20,0)
    t_cpu_trans = calculate_cpu(H,Y,path_A,path_b,20,1)
    t_cpu_slove = calculate_cpu(H,Y,path_A,path_b,20,2)
##########################################gpu部分

    H_p = torch.from_numpy(H).pin_memory()
    Y_p = torch.from_numpy(Y).pin_memory()

    streams = []
    for _ in range(liu):
        streams.append(torch.cuda.Stream())

    H_g = H_p.cuda()
    Y_g = Y_p.cuda()
    A_g = torch.einsum("tak,taj->tkj", H_g, H_g)
    b_g = torch.einsum("tak,ta->tk", H_g, Y_g)
    torch.cuda.synchronize()
    sream(H_p,Y_p,liu,kuai,streams,3,0)
    torch.cuda.synchronize()

    t_gpu = sream(H_p,Y_p,liu,kuai,streams,20,0) 
    t_gpu_trans = sream(H_g,Y_g,liu,kuai,streams,20,1)
    t_gpu_slove = sream(A_g,b_g,liu,kuai,streams,20,2)
    t_gpu_copy = sream(H_p,Y_p,liu,kuai,streams,20,3)
    return np.array([
            round(t_cpu,5),
            round(t_gpu,5),
            round(t_cpu_trans,5),
            round(t_gpu_trans,5),
            round(t_cpu_slove,5),
            round(t_gpu_slove,5),
            round(0,5),
            round(t_gpu_copy,5)
        ])

if __name__ == "__main__":
    print("以下为端到端数据")
    for i in (16,32,64,128):
        arr = onetime(i)
        print(f"天线数为{i}时")
        print("CPU 时间:", arr[0])
        print("GPU 时间:", arr[1])
        print("速度比:", round(arr[0]/arr[1],5))
    print("以下为纯矩阵数据")
    for i in (16,32,64,128):
        print("CPU 时间:", arr[2])
        print("GPU 时间:", arr[3])
        print("速度比:", round(arr[2]/arr[3],5))
        print("cpu时间占比",round(arr[2]/arr[0],5))
        print("gpu时间占比",round(arr[3]/arr[1],5))
    print("以下为纯运算数据")
    for i in (16,32,64,128):
        print("CPU 时间:", arr[4])
        print("GPU 时间:", arr[5])
        print("速度比:", round(arr[4]/arr[5],5))
        print("cpu时间占比",round(arr[4]/arr[0],5))
        print("gpu时间占比",round(arr[5]/arr[1],5))
    print("以下为拷贝时间")
    for i in (16,32,64,128):
        print("CPU 时间:", arr[6])
        print("GPU 时间:", arr[7])
        print("gpu时间占比",round(arr[7]/arr[1],5))
        
#################################################牛逼！！！！！！！！！！！！！！！！