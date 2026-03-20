import torch
torch.set_default_device("cuda" if torch.cuda.is_available() else "cpu")

"""
lr, epochs = 0.1, 100
x = torch.randn(10, 1)
w, b = torch.randn(1, 1, requires_grad = True), torch.zeros(1, requires_grad = True)
with torch.no_grad():
    y_true = x @ w + b + torch.randn(10, 1) * 0.1

for epoch in range(epochs):
    y = x @ w + b
    loss = ((y - y_true) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad

    w.grad.zero_()
    b.grad.zero_()
"""

import torch.nn as nn
import torch.optim as optim 
class LinearRegression(nn.Module):
    def __init__(self, inFeatures, outFeatures):
        super().__init__()
        self.linear = torch.nn.Linear(inFeatures, outFeatures)

    def forward(self, x):
        return self.linear(x)

model = LinearRegression(inFeatures=1, outFeatures=1)
optimizer = optim.Adam(model.parameters(), lr=0.1)
loss_fn = nn.MSELoss()

x = torch.randn(10, 1)
y_true = x + torch.randn(10, 1) * 0.1

epochs = 1000

for epoch in range(epochs):
    y = model(x)
    loss = loss_fn(y, y_true)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (epoch % 100 == 0):
        print("%.8f" % loss.item())
