import numpy as np
import torch
import time

def error(a):
    return np.mean(np.abs(a - X * xinhao))

def caculate(Y_gpu,H_gpu):
    guess = Y_gpu/H_gpu
    p = H_gpu**2
    trust = p / p.sum(axis=1, keepdims=True)
    result = (guess * trust).sum(axis=1)
    return guess,result,p

ant  = 16       # 天线数
t = 20000    # 时刻数
xinhao    = 1.0    # 信号强度
ganrao  = 0.1      # 干扰强度
shuaijian = 0.5    #衰减强度

rng = np.random.default_rng(114514)

H = rng.normal(0, shuaijian, (t, ant)) #(20000,16)
X = rng.choice([-1.0, 1.0], t) #(20000,)
N = rng.normal(0, ganrao, (t, ant))  #(20000,16)
Y = H * (X * xinhao)[:, None] + N #（20000，16）

print("以下为cpu读数")

for _ in range(5):          
    caculate(Y, H)

tz_cpu = []
for _ in range(20):
    t0_cpu = time.perf_counter()
    guess_cpu,result_cpu,p_cpu = caculate(Y,H)
    tz_cpu.append( (time.perf_counter() - t0_cpu) * 1000 )
t_cpu = float(np.median(tz_cpu))
bodong_cpu = (max(tz_cpu) - min(tz_cpu)) / t_cpu * 100

error_plan_cpu = error(result_cpu)
error_compare_cpu = error(guess_cpu.mean(axis=1))
best_cpu = guess_cpu[np.arange(t), p_cpu.argmax(axis=1)]
error_best_cpu = error(best_cpu)

print("总时间",round(t_cpu,5),"ms")
print("时间波动",round(bodong_cpu,5))
print("预计误差",round(error_plan_cpu,5))
print("不加权误差",round(error_compare_cpu,5))
print("最大值误差",round(error_best_cpu,5))

print("以下为gpu读数")

H_gpu = torch.from_numpy(H).cuda()
Y_gpu = torch.from_numpy(Y).cuda()

for _ in range(5):
    caculate(Y_gpu,H_gpu)
torch.cuda.synchronize()


tz_gpu = []
for _ in range(20):
    torch.cuda.synchronize()
    t0_gpu = time.perf_counter()
    guess_gpu,result_gpu,p_gpu = caculate(Y_gpu,H_gpu)
    torch.cuda.synchronize()
    tz_gpu.append( (time.perf_counter() - t0_gpu) * 1000 )
t_gpu = float(np.median(tz_gpu))
bodong_gpu = (max(tz_gpu) - min(tz_gpu)) / t_gpu * 100

result_np = result_gpu.cpu().numpy()
guess_np  = guess_gpu.cpu().numpy()       
p_np      = p_gpu.cpu().numpy()   

error_plan_gpu = error(result_np)
error_compare_gpu = error(guess_np.mean(axis=1))
best_gpu = guess_np[np.arange(t), p_np.argmax(axis=1)]
error_best_gpu = error(best_gpu)

print("总时间",round(t_gpu,5),"ms")
print("时间波动",round(bodong_gpu,5))
print("预计误差",round(error_plan_gpu,5))
print("不加权误差",round(error_compare_gpu,5))
print("最大值误差",round(error_best_gpu,5))

print("以下为对比")
print("时间cpu/gpu=",round(t_cpu/t_gpu,5))
print("时间波动cpu/gpu=",round(bodong_cpu/bodong_gpu,5))
