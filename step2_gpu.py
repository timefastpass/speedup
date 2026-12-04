import numpy as np
import torch
import time

def error(a,X,xinhao):
    return np.mean(np.abs(a - X * xinhao))

def caculate(Y_gpu,H_gpu):
    guess = Y_gpu/H_gpu
    p = H_gpu**2
    trust = p / p.sum(axis=1, keepdims=True)
    result = (guess * trust).sum(axis=1)
    return guess,result,p

def panziang(H_p,Y_p):
    H_gpu = H_p.cuda()
    Y_gpu = Y_p.cuda()
    return caculate(Y_gpu,H_gpu)[1]

def sream(Hp,Yp,liu,kuai,streams):
    t = Hp.shape[0]
    out = torch.empty(t, device="cuda", dtype=torch.float64)
    size = t//kuai
    for k in range(kuai):
        with torch.cuda.stream(streams[k % liu]):
            i = k * size
            if k == kuai - 1:
                j=t
            else: 
                j=(k + 1) * size
            H_gpu = Hp[i:j].cuda(non_blocking=True)
            Y_gpu = Yp[i:j].cuda(non_blocking=True)
            out[i:j] = caculate(Y_gpu, H_gpu)[1]
    return out

def onetime(ant):
    t = 40000          # 时刻数
    xinhao    = 1.0    # 信号强度
    ganrao  = 0.1      # 干扰强度
    shuaijian = 0.5    #衰减强度
    liu = 4            #cuda流条数
    kuai = 4           #cuda流块数
    rng = np.random.default_rng(28)

    H = rng.normal(0, shuaijian, (t, ant)) #(20000,16)
    X = rng.choice([-1.0, 1.0], t) #(20000,)
    N = rng.normal(0, ganrao, (t, ant))  #(20000,16)
    Y = H * (X * xinhao)[:, None] + N #（20000，16）

########################################################################### cpu部分

    for _ in range(5):          
        caculate(Y, H)

    tz_cpu = []
    for _ in range(20):
        t0_cpu = time.perf_counter()
        guess_cpu,result_cpu,p_cpu = caculate(Y,H)
        tz_cpu.append( (time.perf_counter() - t0_cpu) * 1000 )
    t_cpu = float(np.median(tz_cpu))

############################################################################ GPU部分

    H_p = torch.from_numpy(H).pin_memory()
    Y_p = torch.from_numpy(Y).pin_memory()
    streams = []
    for _ in range(liu):
        streams.append(torch.cuda.Stream())
    
    for _ in range(5):
        sream(H_p,Y_p,liu,kuai,streams)
    torch.cuda.synchronize()

    tz_gpu = []
    for _ in range(20):
        torch.cuda.synchronize()
        t0_gpu = time.perf_counter()
        result_gpu = sream(H_p,Y_p,liu,kuai,streams)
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