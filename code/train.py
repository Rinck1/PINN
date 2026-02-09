import torch
import numpy as np
from model import PINN
from utils import load_data, sample_interior, sample_ic, sample_bc, visualize

# 物理参数
nu = 0.01 / np.pi

# 数据加载
x, t, u_ref = load_data("../burgers_shock.mat")
Nx, Nt = u_ref.shape

# 定义残差计算函数
def burgers_residual(model, x, t):
    x.requires_grad_(True)
    t.requires_grad_(True)

    u = model(x, t)
    u_t = torch.autograd.grad(
        u, t, torch.ones_like(u),
        create_graph=True
    )[0]

    u_x = torch.autograd.grad(
        u, x, torch.ones_like(u),
        create_graph=True
    )[0]

    u_xx = torch.autograd.grad(
        u_x, x, torch.ones_like(u_x),
        create_graph=True
    )[0]

    return u_t + u * u_x - nu * u_xx

# 训练参数
epochs = 50000
Nf, Nic, Nbc = 10000, 2000, 2000
lr = 8e-4

# 初始化模型和优化器
model = PINN()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)


scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5000, gamma=0.8)

# 训练循环
print("Start training...")
for epoch in range(epochs):
    optimizer.zero_grad()

    # PDE
    x_f, t_f = sample_interior(Nf)
    f = burgers_residual(model, x_f, t_f)
    loss_pde = torch.mean(f**2)

    # IC
    x0, t0, u0 = sample_ic(Nic)
    u_pred0 = model(x0, t0)
    loss_ic = torch.mean((u_pred0 - u0)**2)

    # BC
    xl, xr, tb = sample_bc(Nbc)
    loss_bc = torch.mean(model(xl, tb)**2) + torch.mean(model(xr, tb)**2)

    loss = loss_pde + loss_ic + loss_bc
    loss.backward()
    optimizer.step()
    
    # 更新学习率
    scheduler.step()

    if epoch % 1000 == 0:
        current_lr = optimizer.param_groups[0]['lr']
        print(f"{epoch:5d} | Total {loss.item():.3e} | PDE {loss_pde.item():.3e} | LR {current_lr:.1e}")


X, T = np.meshgrid(x, t, indexing="ij")

with torch.no_grad():
    u_pred = model(
        torch.tensor(X.reshape(-1,1), dtype=torch.float32),
        torch.tensor(T.reshape(-1,1), dtype=torch.float32)
    ).numpy().reshape(Nx, Nt)

# 计算相对L2误差
num = np.linalg.norm(u_pred - u_ref)
den = np.linalg.norm(u_ref)
L2 = num / den
print(f"\nRelative L2 error: {L2:.4e}")

# 可视化结果
visualize(x, t, u_ref, u_pred)
