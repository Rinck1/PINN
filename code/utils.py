import torch
import numpy as np
import matplotlib.pyplot as plt
import scipy.io

# 数据加载
def load_data(file_path):
    data = scipy.io.loadmat(file_path)
    x = data["x"].flatten()[:, None]
    t = data["t"].flatten()[:, None]
    u_ref = np.real(data["usol"])
    return x, t, u_ref

# 采样函数
def sample_interior(N):
    x = 2 * torch.rand(N, 1) - 1
    t = torch.rand(N, 1)
    return x, t

def sample_ic(N):
    x = 2 * torch.rand(N, 1) - 1
    t = torch.zeros_like(x)
    u = -torch.sin(torch.pi * x)
    return x, t, u

def sample_bc(N):
    t = torch.rand(N, 1)
    x_l = -torch.ones_like(t)
    x_r = torch.ones_like(t)
    return x_l, x_r, t

# 可视化函数
def visualize_results(x, t, u_ref, u_pred, save_path="visualization.png"):
    # 设置字体
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题
    
    x_1d = x.squeeze()
    t_1d = t.squeeze()

    # 绘制时空域热力图
    plt.figure(figsize=(12, 8))

    # Ground Truth
    plt.subplot(221)
    plt.imshow(u_ref.T, cmap="jet", aspect="auto")
    plt.title("Ground Truth")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.colorbar()

    # Prediction
    plt.subplot(222)
    plt.imshow(u_pred.T, cmap="jet", aspect="auto")
    plt.title("Prediction")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.colorbar()

    # 绘制特定时刻的u沿x分布曲线
    plt.subplot(212)
    times = [0.0, 0.25, 0.5, 0.75, 1.0]
    for t_val in times:
        t_idx = np.argmin(np.abs(t_1d - t_val))
        u_ref_t = u_ref[:, t_idx]
        u_pred_t = u_pred[:, t_idx]
        plt.plot(x_1d, u_ref_t, label=f"t={t_val:.2f}")
        plt.plot(x_1d, u_pred_t, '--')

    plt.title("u(x) at different times")
    plt.xlabel("x")
    plt.ylabel("u")
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Visualization saved as '{save_path}'")
    plt.show()
