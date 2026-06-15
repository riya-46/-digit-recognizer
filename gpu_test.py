import torch
import time

device = torch.device("cuda")

x = torch.rand(10000, 10000).to(device)
y = torch.rand(10000, 10000).to(device)

start = time.time()

z = torch.matmul(x, y)

torch.cuda.synchronize()

print("Time:", time.time() - start)
print("Device:", z.device)