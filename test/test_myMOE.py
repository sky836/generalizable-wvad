import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from calflops import calculate_flops
import torch

from torchinfo import summary

from src.MOE.myMOE import Gate, MemoryExpert, SparseMoE, Moe, MoEMemoryLayer


d_model = 512
num_experts = 24
top_k = 2
capacity_factor = 1
nums = 60
N = 256
D = 512
device = "cuda" if torch.cuda.is_available() else "cpu"

# expert = MemoryExpert(nums, d_model)
model = SparseMoE(d_model, num_experts, top_k, gate = Gate, capacity_factor=capacity_factor)
# model = DenseMoe(d_model, num_experts, top_k, capacity_factor=capacity_factor)
# model = MoEMemoryLayer(num_experts, d_model, top_k)

input_shape = 1, N, D
input = torch.randn(1, N, D).to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"总参数量: {total_params:,}")
print(f"可训练参数量: {trainable_params:,}")
print(f"模型大小: {total_params * 4 / 1024 / 1024:.2f} MB (假设 float32 每参数4字节)")

summary(
        model,
        input_size=input_shape,
        verbose=2,
        depth=1
)

# Compute FLOPs
flops = macs = flops_params = -1
flops, macs, flops_params = calculate_flops(model, input_shape, print_detailed=False, print_results=False)
print("FLOPs 计算结果：")
print(f"  FLOPs       : {flops} ")
print(f"  MACs        : {macs}")
print(f"  FLOPs params: {flops_params}")


# GPU memory use when running on CUDA
max_memory = None
model.eval()
with torch.no_grad():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    _ = model(input)

    if torch.cuda.is_available():
        max_memory = torch.cuda.max_memory_allocated() / 1024 / 1024  # MB
        print(f"GPU 显存峰值使用: {max_memory:.2f} MB")
