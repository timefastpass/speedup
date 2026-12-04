import csv
import numpy as np
from step2_gpu import onetime
list = (16, 32, 64, 128)
FE = "results.csv"
biaotou = ["天线数", "CPU_ms", "GPU_ms", "加速比", ]

result = [] 
for i, ant in enumerate(list, 1):
    arr = onetime(ant)
    result.append([
        ant,
        arr[0],         
        arr[1],        
        arr[2],                        
    ])

with open(FE, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(biaotou)        
    w.writerows(result)       