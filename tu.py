import matplotlib
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np

data = np.genfromtxt("results.csv", delimiter=",", names=True, encoding="utf-8-sig")

ant = data["天线数"]
cpu = data["CPU_ms"]
gpu = data["GPU_ms"]
bi = data["加速比"]

fig, arrs = plt.subplots(1, 2, figsize=(11, 4.2))

arr = arrs[0]                            
arr.plot(ant, cpu, "o-", label="CPU (numpy)")   
arr.plot(ant, gpu, "s-", label="GPU (PyTorch)") 
arr.set_yscale("log")                      
arr.set_xlabel("天线数")                  
arr.set_ylabel("单次耗时 / ms（对数）")   
arr.set_title("CPU 与 GPU 计算耗时对比")     
arr.set_xticks(ant)                       
arr.grid(True, which="both", alpha=0.3)    
arr.legend()                               

arr = arrs[1]                                    
arr.plot(ant, bi , "o-", markersize=7)       
for x, y in zip(ant, bi):                  
    arr.annotate(f"{y:.1f}×", (x, y),             
                textcoords="offset points",      
                xytext=(0, 10), ha="center")     
arr.set_xlabel("天线数 N")
arr.set_ylabel("加速比(CPU / GPU)")
arr.set_title("GPU 相对 CPU 的加速比")
arr.set_xticks(ant)
arr.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("fig1_耗时与加速比.png", dpi=300, bbox_inches="tight")