import torch
import time

print("=" * 60)
print("RTX 4060 Ti GPU 性能测试")
print("=" * 60)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ========== 测试1：矩阵乘法 ==========
print("\n" + "-" * 40)
print("测试1: 大矩阵乘法 (10000x10000)")
print("-" * 40)

a = torch.randn(10000, 10000).to(device)
b = torch.randn(10000, 10000).to(device)

start = time.time()
c = torch.mm(a, b)
torch.cuda.synchronize()
elapsed = time.time() - start
print(f"耗时: {elapsed:.2f} 秒")

# ========== 测试2：卷积运算 ==========
print("\n" + "-" * 40)
print("测试2: 卷积运算 (模拟CNN)")
print("-" * 40)

# 模拟一个简单的卷积层: batch=64, channel=3, 224x224 图像
x = torch.randn(64, 3, 224, 224).to(device)
conv = torch.nn.Conv2d(3, 64, kernel_size=3, padding=1).to(device)

start = time.time()
y = conv(x)
torch.cuda.synchronize()
elapsed = time.time() - start
print(f"输入形状: {x.shape}")
print(f"输出形状: {y.shape}")
print(f"耗时: {elapsed:.2f} 秒")

# ========== 测试3：显存信息 ==========
print("\n" + "-" * 40)
print("测试3: 显存使用情况")
print("-" * 40)
if torch.cuda.is_available():
    print(f"当前显存占用: {torch.cuda.memory_allocated(0) / 1024**2:.1f} MB")
    print(f"缓存显存: {torch.cuda.memory_reserved(0) / 1024**2:.1f} MB")
    print(f"最大显存占用: {torch.cuda.max_memory_allocated(0) / 1024**2:.1f} MB")

print("\n" + "=" * 60)
print("✅ GPU 测试全部通过！PyTorch 环境配置完成。")