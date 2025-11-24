"""
CasADi MPCチュートリアル
Model Predictive Control (モデル予測制御)
シンプルな台車の位置制御とカートポールシステム
"""
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# 日本語フォント設定
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Hiragino Sans', 'Yu Gothic', 'Meirio', 'Takao', 'IPAexGothic', 'IPAPGothic']
plt.rcParams['axes.unicode_minus'] = False  # マイナス記号の文字化け対策

print("=" * 60)
print("MPC (Model Predictive Control) チュートリアル")
print("=" * 60)

# ============================================================
# 例1: シンプルな台車の位置制御
# ============================================================
print("\n1. 台車の位置制御MPC")
print("-" * 60)

# ============================================================
# システムパラメータ
# ============================================================
dt = 0.1      # サンプリング時間 [秒]: 制御入力を更新する時間間隔
N = 20        # 予測ホライゾン: 未来何ステップ先まで予測するか
T_sim = 50    # シミュレーション時間 [ステップ]: 全体のシミュレーション長さ

# ============================================================
# 状態変数と制御入力の定義
# ============================================================
# 状態変数: x = [位置, 速度]^T (2次元ベクトル)
# - x[0]: 台車の位置 [m]
# - x[1]: 台車の速度 [m/s]
x = ca.SX.sym('x', 2)

# 制御入力: u = 加速度 [m/s^2]
# 台車に加える加速度を制御する
u = ca.SX.sym('u')

# ============================================================
# 離散時間システムモデル (Euler法による離散化)
# ============================================================
# 連続時間での運動方程式:
#   d(位置)/dt = 速度
#   d(速度)/dt = 加速度 = u
#
# これをEuler法で離散化すると:
#   位置[k+1] = 位置[k] + 速度[k] * dt
#   速度[k+1] = 速度[k] + u[k] * dt
#
# 行列形式で表現: x[k+1] = A*x[k] + B*u[k]
#
# A = [[1, dt],     状態遷移行列
#      [0,  1]]     - A[0,0]=1: 位置は前ステップの位置を保持
#                   - A[0,1]=dt: 速度の影響を位置に加える
#                   - A[1,0]=0: 速度は位置に依存しない
#                   - A[1,1]=1: 速度は前ステップの速度を保持
#
# B = [[0  ],       制御入力行列
#      [dt ]]       - B[0]=0: 加速度は位置に直接影響しない
#                   - B[1]=dt: 加速度が速度に影響

A = ca.DM([[1, dt],   # 状態遷移行列 A (2x2)
           [0, 1]])
B = ca.DM([[0],       # 制御入力行列 B (2x1)
           [dt]])

# 次ステップの状態を計算: x[k+1] = A*x[k] + B*u[k]
x_next = A @ x + B * u

print("システムモデル:")
print(f"  状態: x = [位置, 速度]^T")
print(f"  制御: u = 加速度")
print(f"  離散化: x[k+1] = A*x[k] + B*u[k]")
print(f"  A = \n{A}")
print(f"  B = \n{B}")

# CasADi関数化
f = ca.Function('f', [x, u], [x_next])

print(f"状態方程式: x[k+1] = f(x[k], u[k])")
print(f"状態変数: [位置, 速度]")
print(f"制御入力: 加速度")
print(f"予測ホライゾン: {N}ステップ, サンプリング時間: {dt}秒")

# ============================================================
# MPC問題の定義
# ============================================================

def setup_mpc(N, dt, Q, R, x_ref):
    """MPC問題をセットアップ"""
    
    # 最適化変数
    opti = ca.Opti()
    
    # 決定変数
    X = opti.variable(2, N+1)  # 状態軌道
    U = opti.variable(1, N)    # 制御入力系列
    
    # パラメータ
    X0 = opti.parameter(2, 1)  # 初期状態
    X_ref = opti.parameter(2, 1)  # 目標状態
    
    # コスト関数
    cost = 0
    for k in range(N):
        # 状態コスト
        state_error = X[:, k] - X_ref
        cost += state_error.T @ Q @ state_error
        # 制御入力コスト
        cost += U[:, k].T @ R @ U[:, k]
    
    # 終端コスト
    terminal_error = X[:, N] - X_ref
    cost += terminal_error.T @ Q @ terminal_error
    
    opti.minimize(cost)
    
    # 動力学制約
    for k in range(N):
        opti.subject_to(X[:, k+1] == f(X[:, k], U[:, k]))
    
    # 初期状態制約
    opti.subject_to(X[:, 0] == X0)
    
    # 制御入力制約
    u_max = 2.0
    for k in range(N):
        opti.subject_to(opti.bounded(-u_max, U[:, k], u_max))
    
    # ソルバー設定
    opts = {
        'ipopt.print_level': 0,
        'print_time': 0,
        'ipopt.max_iter': 100
    }
    opti.solver('ipopt', opts)
    
    return opti, X, U, X0, X_ref

# 重み行列
Q = ca.DM.eye(2) * np.array([10, 1])  # 位置を重視
R = ca.DM.eye(1) * 0.1

# 目標状態
x_ref = ca.DM([5.0, 0.0])  # 位置5m, 速度0

# MPCセットアップ
opti, X, U, X0, X_ref = setup_mpc(N, dt, Q, R, x_ref)

# ============================================================
# シミュレーション
# ============================================================
print("\nシミュレーション実行中...")

# 初期状態
x_current = np.array([0.0, 0.0])

# 記録用
x_history = [x_current.copy()]
u_history = []

for t in range(T_sim):
    # パラメータ設定
    opti.set_value(X0, x_current)
    opti.set_value(X_ref, x_ref)
    
    # 最適化求解
    try:
        sol = opti.solve()
        u_opt = sol.value(U[:, 0])
    except:
        print(f"警告: ステップ {t} で最適化失敗")
        u_opt = 0
    
    # システムに制御入力を適用
    x_current = np.array(f(x_current, u_opt)).flatten()
    
    # 記録
    x_history.append(x_current.copy())
    u_history.append(u_opt)

x_history = np.array(x_history)
u_history = np.array(u_history)

print(f"最終位置: {x_history[-1, 0]:.3f}m (目標: {float(x_ref[0])}m)")
print(f"最終速度: {x_history[-1, 1]:.3f}m/s (目標: {float(x_ref[1])}m/s)")

# ============================================================
# 例2: カートポール (倒立振子) のMPC
# ============================================================
print("\n" + "=" * 60)
print("2. カートポール (倒立振子) のMPC")
print("-" * 60)

# システムパラメータ
M = 1.0   # カート質量 [kg]
m = 0.1   # ポール質量 [kg]
L = 0.5   # ポール長さ [m]
g = 9.81  # 重力加速度 [m/s^2]
dt_cp = 0.05  # サンプリング時間
N_cp = 30     # 予測ホライゾン
T_sim_cp = 200  # シミュレーション時間

# 状態変数: [カート位置, カート速度, ポール角度, ポール角速度]
x_cp = ca.SX.sym('x', 4)
u_cp = ca.SX.sym('u')  # カートへの力

# 連続時間の状態方程式 (非線形)
# 簡略化された運動方程式
x_pos, x_vel, theta, theta_dot = x_cp[0], x_cp[1], x_cp[2], x_cp[3]

# 運動方程式
sin_theta = ca.sin(theta)
cos_theta = ca.cos(theta)

temp = (u_cp + m * L * theta_dot**2 * sin_theta) / (M + m)
theta_ddot = (g * sin_theta - cos_theta * temp) / (L * (4/3 - m * cos_theta**2 / (M + m)))
x_ddot = temp - m * L * theta_ddot * cos_theta / (M + m)

# 状態微分
x_dot = ca.vertcat(
    x_vel,
    x_ddot,
    theta_dot,
    theta_ddot
)

# Runge-Kutta 4次積分
k1 = x_dot
k2 = ca.substitute(x_dot, x_cp, x_cp + dt_cp/2 * k1)
k3 = ca.substitute(x_dot, x_cp, x_cp + dt_cp/2 * k2)
k4 = ca.substitute(x_dot, x_cp, x_cp + dt_cp * k3)
x_next_cp = x_cp + dt_cp/6 * (k1 + 2*k2 + 2*k3 + k4)

f_cp = ca.Function('f_cp', [x_cp, u_cp], [x_next_cp])

print(f"状態変数: [カート位置, カート速度, ポール角度, ポール角速度]")
print(f"制御入力: カートへの力")
print(f"予測ホライゾン: {N_cp}ステップ")

# MPC問題の定義
opti_cp = ca.Opti()

X_cp = opti_cp.variable(4, N_cp+1)
U_cp = opti_cp.variable(1, N_cp)
X0_cp = opti_cp.parameter(4, 1)

# コスト関数 (直立させて中央に維持)
Q_cp = ca.diag(ca.DM([10, 1, 100, 10]))  # 角度を特に重視
R_cp = 0.01

cost_cp = 0
x_ref_cp = ca.DM([0, 0, 0, 0])  # 中央で直立

for k in range(N_cp):
    state_error = X_cp[:, k] - x_ref_cp
    cost_cp += state_error.T @ Q_cp @ state_error
    cost_cp += R_cp * U_cp[:, k]**2

terminal_error = X_cp[:, N_cp] - x_ref_cp
cost_cp += terminal_error.T @ Q_cp @ terminal_error

opti_cp.minimize(cost_cp)

# 動力学制約
for k in range(N_cp):
    opti_cp.subject_to(X_cp[:, k+1] == f_cp(X_cp[:, k], U_cp[:, k]))

opti_cp.subject_to(X_cp[:, 0] == X0_cp)

# 制約
u_max_cp = 20.0
for k in range(N_cp):
    opti_cp.subject_to(opti_cp.bounded(-u_max_cp, U_cp[:, k], u_max_cp))

opts_cp = {'ipopt.print_level': 0, 'print_time': 0, 'ipopt.max_iter': 100}
opti_cp.solver('ipopt', opts_cp)

# シミュレーション
print("\nカートポールシミュレーション実行中...")

x_current_cp = np.array([0.0, 0.0, 0.2, 0.0])  # 初期角度20度傾いた状態

x_history_cp = [x_current_cp.copy()]
u_history_cp = []

for t in range(T_sim_cp):
    opti_cp.set_value(X0_cp, x_current_cp)
    
    try:
        sol_cp = opti_cp.solve()
        u_opt_cp = sol_cp.value(U_cp[:, 0])
    except:
        u_opt_cp = 0
    
    x_current_cp = np.array(f_cp(x_current_cp, u_opt_cp)).flatten()
    
    x_history_cp.append(x_current_cp.copy())
    u_history_cp.append(u_opt_cp)

x_history_cp = np.array(x_history_cp)
u_history_cp = np.array(u_history_cp)

print(f"最終角度: {np.rad2deg(x_history_cp[-1, 2]):.2f}度 (目標: 0度)")
print(f"最終位置: {x_history_cp[-1, 0]:.3f}m (目標: 0m)")

# ============================================================
# 可視化
# ============================================================
print("\n" + "=" * 60)
print("可視化")
print("=" * 60)

fig, axes = plt.subplots(3, 2, figsize=(14, 12))

# --- グラフ1: 台車の位置 ---
ax = axes[0, 0]
time = np.arange(len(x_history)) * dt
ax.plot(time, x_history[:, 0], 'b-', linewidth=2, label='実際の位置')
ax.axhline(y=float(x_ref[0]), color='r', linestyle='--', label='目標位置')
ax.set_xlabel('時間 [s]')
ax.set_ylabel('位置 [m]')
ax.set_title('台車の位置制御')
ax.legend()
ax.grid(True, alpha=0.3)

# --- グラフ2: 台車の速度 ---
ax = axes[0, 1]
ax.plot(time, x_history[:, 1], 'g-', linewidth=2, label='速度')
ax.axhline(y=float(x_ref[1]), color='r', linestyle='--', label='目標速度')
ax.set_xlabel('時間 [s]')
ax.set_ylabel('速度 [m/s]')
ax.set_title('台車の速度')
ax.legend()
ax.grid(True, alpha=0.3)

# --- グラフ3: 台車の制御入力 ---
ax = axes[1, 0]
time_u = np.arange(len(u_history)) * dt
ax.plot(time_u, u_history, 'r-', linewidth=2)
ax.axhline(y=2.0, color='k', linestyle='--', alpha=0.5, label='制約')
ax.axhline(y=-2.0, color='k', linestyle='--', alpha=0.5)
ax.set_xlabel('時間 [s]')
ax.set_ylabel('加速度 [m/s²]')
ax.set_title('台車の制御入力')
ax.legend()
ax.grid(True, alpha=0.3)

# --- グラフ4: カートポールの角度 ---
ax = axes[1, 1]
time_cp = np.arange(len(x_history_cp)) * dt_cp
ax.plot(time_cp, np.rad2deg(x_history_cp[:, 2]), 'b-', linewidth=2, label='ポール角度')
ax.axhline(y=0, color='r', linestyle='--', label='目標 (直立)')
ax.set_xlabel('時間 [s]')
ax.set_ylabel('角度 [度]')
ax.set_title('カートポール: ポール角度')
ax.legend()
ax.grid(True, alpha=0.3)

# --- グラフ5: カートポールの位置 ---
ax = axes[2, 0]
ax.plot(time_cp, x_history_cp[:, 0], 'g-', linewidth=2, label='カート位置')
ax.axhline(y=0, color='r', linestyle='--', label='目標位置')
ax.set_xlabel('時間 [s]')
ax.set_ylabel('位置 [m]')
ax.set_title('カートポール: カート位置')
ax.legend()
ax.grid(True, alpha=0.3)

# --- グラフ6: カートポールの制御入力 ---
ax = axes[2, 1]
time_u_cp = np.arange(len(u_history_cp)) * dt_cp
ax.plot(time_u_cp, u_history_cp, 'r-', linewidth=2)
ax.axhline(y=u_max_cp, color='k', linestyle='--', alpha=0.5, label='制約')
ax.axhline(y=-u_max_cp, color='k', linestyle='--', alpha=0.5)
ax.set_xlabel('時間 [s]')
ax.set_ylabel('力 [N]')
ax.set_title('カートポール: 制御入力')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('03_mpc_output.png', dpi=150)
print("グラフを '03_mpc_output.png' に保存しました")
plt.show()

print("\n✓ MPCチュートリアル完了!")
