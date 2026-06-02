# quick_train.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 创建简单数据集
X = torch.randn(1000, 20).cuda()
y = torch.randint(0, 2, (1000,)).cuda()
dataset = TensorDataset(X, y)
loader = DataLoader(dataset, batch_size=32)

# 简单模型
model = nn.Sequential(
    nn.Linear(20, 64),
    nn.ReLU(),
    nn.Linear(64, 2)
).cuda()

# 训练
optimizer = torch.optim.Adam(model.parameters())
criterion = nn.CrossEntropyLoss()

print("开始训练...")
for epoch in range(3):
    for x_batch, y_batch in loader:
        optimizer.zero_grad()
        loss = criterion(model(x_batch), y_batch)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
print("训练完成！")