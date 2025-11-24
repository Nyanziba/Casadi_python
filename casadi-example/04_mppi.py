"""
CasADi MPPIチュートリアル
Model Predictive Path Integral Control
サンプリングベースの確率的制御手法
"""
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt

# 日本語フォント設定
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Hiragino Sans', 'Yu Gothic', 'Meirio', 'Takao', 'IPAexGothic', 'IPAPGothic']
plt.rcParams['axes.unicode_minus'] = False  # マイナス記号の文字化け対策

print("=" * 60)
print("MPPI (Model Predictive Path Integral) チュートリアル")
print("=" * 60)

# ============================================================
# MPPIアルゴリズムの実装
# ============================================================

class MPPI:
    """
    Model Predictive Path Integral Controller
    
    確率的サンプリングに基づく制御手法
    - 多数の軌道をサンプリング
    - コストに基づいて重み付け平均
    - ロバストで非線形システムに適用可能
    """
    
    def __init__(self, dynamics, cost_func, horizon, num_samples, 
                 lambda_param, sigma, dt, u_dim, u_min, u_max):
        """
        Parameters:
        - dynamics: システムの動力学関数 f(x, u)
        - cost_func: ステージコスト関数 c(x, u)
        - horizon: 予測ホライゾン
        - num_samples: サンプル数
        - lambda_param: 温度パラメータ
        - sigma: 探索ノイズの標準偏差
        - dt: サンプリング時間
        - u_dim: 制御入力の次元
        - u_min, u_max: 制御入力の制約
        """
        self.f = dynamics
        self.cost = cost_func
        self.H = horizon
        self.K = num_samples
        self.lambda_ = lambda_param
        self.sigma = sigma
        self.dt = dt
        self.u_dim = u_dim
        self.u_min = u_min
        self.u_max = u_max
        
        # 制御入力系列の初期化
        self.U = np.zeros((self.H, self.u_dim))
    
    def rollout(self, x0, U_noisy):
        """ノイズ付き制御入力で軌道をロールアウト"""
        x = x0.copy()
        total_cost = 0
        
        for t in range(self.H):
            # コスト計算
            cost_t = self.cost(x, U_noisy[t])
            total_cost += cost_t
            
            # 状態更新
            x = np.array(self.f(x, U_noisy[t])).flatten()
        
        # 終端コスト
        terminal_cost = self.cost(x, np.zeros(self.u_dim))
        total_cost += terminal_cost
        
        return total_cost
    
    def compute_control(self, x0):
        """現在の状態に対する制御入力を計算"""
        
        # ノイズサンプリング
        epsilon = np.random.normal(0, self.sigma, (self.K, self.H, self.u_dim))
        
        # コスト計算
        costs = np.zeros(self.K)
        
        for k in range(self.K):
            # ノイズ付き制御入力系列
            U_noisy = self.U + epsilon[k]
            # 制約を満たすようにクリップ
            U_noisy = np.clip(U_noisy, self.u_min, self.u_max)
            
            # 軌道のコスト計算
            costs[k] = self.rollout(x0, U_noisy)
        
        # 重みの計算 (ソフトマックス)
        min_cost = np.min(costs)
        exp_costs = np.exp(-(costs - min_cost) / self.lambda_)
        weights = exp_costs / np.sum(exp_costs)
        
        # 重み付き平均で制御入力を更新
        for t in range(self.H):
            weighted_noise = np.zeros(self.u_dim)
            for k in range(self.K):
                weighted_noise += weights[k] * epsilon[k, t]
            
            self.U[t] += weighted_noise
            self.U[t] = np.clip(self.U[t], self.u_min, self.u_max)
        
        # 最初の制御入力を返す
        u_opt = self.U[0].copy()
        
        # 制御系列をシフト
        self.U[:-1] = self.U[1:]
        self.U[-1] = 0
        
        return u_opt, np.min(costs), weights

# ============================================================
# 例1: シンプルな2D目標到達問題
# ============================================================
print("\n1. 2D目標到達問題")
print("-" * 60)

# システムパラメータ
dt = 0.1
T_sim = 100

# システム: 二重積分器 (位置と速度)
# 状態: [x, y, vx, vy]
# 制御: [ax, ay]
def dynamics_2d(x, u):
    """2D二重積分器の動力学"""
    x_next = x.copy()
    x_next[0] = x[0] + x[2] * dt  # x位置
    x_next[1] = x[1] + x[3] * dt  # y位置
    x_next[2] = x[2] + u[0] * dt  # x速度
    x_next[3] = x[3] + u[1] * dt  # y速度
    return x_next

# コスト関数
target = np.array([5.0, 5.0, 0.0, 0.0])

def cost_2d(x, u):
    """位置誤差と制御入力のコスト"""
    Q = np.diag([10, 10, 1, 1])
    R = np.diag([0.1, 0.1])
    
    state_cost = (x - target).T @ Q @ (x - target)
    control_cost = u.T @ R @ u
    
    return state_cost + control_cost

# MPPIコントローラの設定
mppi_2d = MPPI(
    dynamics=dynamics_2d,
    cost_func=cost_2d,
    horizon=20,
    num_samples=100,
    lambda_param=1.0,
    sigma=0.5,
    dt=dt,
    u_dim=2,
    u_min=np.array([-2.0, -2.0]),
    u_max=np.array([2.0, 2.0])
)

print(f"目標位置: ({target[0]}, {target[1]})")
print(f"ホライゾン: {mppi_2d.H}, サンプル数: {mppi_2d.K}")
print("\nシミュレーション実行中...")

# シミュレーション
x_current = np.array([0.0, 0.0, 0.0, 0.0])
x_history_2d = [x_current.copy()]
u_history_2d = []
cost_history_2d = []

for t in range(T_sim):
    u_opt, min_cost, weights = mppi_2d.compute_control(x_current)
    
    x_current = dynamics_2d(x_current, u_opt)
    
    x_history_2d.append(x_current.copy())
    u_history_2d.append(u_opt)
    cost_history_2d.append(min_cost)
    
    if t % 20 == 0:
        print(f"t={t}: 位置=({x_current[0]:.2f}, {x_current[1]:.2f}), コスト={min_cost:.2f}")

x_history_2d = np.array(x_history_2d)
u_history_2d = np.array(u_history_2d)
cost_history_2d = np.array(cost_history_2d)

print(f"\n最終位置: ({x_history_2d[-1, 0]:.3f}, {x_history_2d[-1, 1]:.3f})")
print(f"目標位置: ({target[0]}, {target[1]})")

# ============================================================
# 例2: 障害物回避問題
# ============================================================
print("\n" + "=" * 60)
print("2. 障害物回避問題")
print("-" * 60)

# 障害物の位置 (x, y, 半径)
obstacles = [
    (2.5, 2.5, 0.5),
    (4.0, 1.5, 0.6),
    (3.0, 4.0, 1.5)
]

def cost_with_obstacles(x, u):
    """障害物回避を含むコスト関数"""
    Q = np.diag([10, 10, 1, 1])
    R = np.diag([0.1, 0.1])
    
    # 目標への距離コスト
    state_cost = (x - target).T @ Q @ (x - target)
    control_cost = u.T @ R @ u
    
    # 障害物回避コスト
    obstacle_cost = 0
    for obs_x, obs_y, obs_r in obstacles:
        dist = np.sqrt((x[0] - obs_x)**2 + (x[1] - obs_y)**2)
        if dist < obs_r + 0.3:  # 安全マージン
            # 指数関数的なペナルティ
            obstacle_cost += 100 * np.exp(-5 * (dist - obs_r))
    
    return state_cost + control_cost + obstacle_cost

# MPPIコントローラ (障害物回避版)
mppi_obs = MPPI(
    dynamics=dynamics_2d,
    cost_func=cost_with_obstacles,
    horizon=25,
    num_samples=150,
    lambda_param=1.0,
    sigma=0.8,
    dt=dt,
    u_dim=2,
    u_min=np.array([-2.0, -2.0]),
    u_max=np.array([2.0, 2.0])
)

print("障害物:")
for i, (ox, oy, r) in enumerate(obstacles):
    print(f"  {i+1}: 位置=({ox}, {oy}), 半径={r}")

print("\nシミュレーション実行中...")

# シミュレーション
x_current_obs = np.array([0.0, 0.0, 0.0, 0.0])
x_history_obs = [x_current_obs.copy()]
u_history_obs = []
cost_history_obs = []

for t in range(T_sim):
    u_opt, min_cost, weights = mppi_obs.compute_control(x_current_obs)
    
    x_current_obs = dynamics_2d(x_current_obs, u_opt)
    
    x_history_obs.append(x_current_obs.copy())
    u_history_obs.append(u_opt)
    cost_history_obs.append(min_cost)
    
    if t % 20 == 0:
        print(f"t={t}: 位置=({x_current_obs[0]:.2f}, {x_current_obs[1]:.2f})")

x_history_obs = np.array(x_history_obs)
u_history_obs = np.array(u_history_obs)

print(f"\n最終位置: ({x_history_obs[-1, 0]:.3f}, {x_history_obs[-1, 1]:.3f})")

# ============================================================
# 可視化
# ============================================================
print("\n" + "=" * 60)
print("可視化")
print("=" * 60)

fig = plt.figure(figsize=(16, 10))

# --- グラフ1: 2D軌道 (障害物なし) ---
ax1 = plt.subplot(2, 3, 1)
ax1.plot(x_history_2d[:, 0], x_history_2d[:, 1], 'b-', linewidth=2, label='軌道')
ax1.plot(x_history_2d[0, 0], x_history_2d[0, 1], 'go', markersize=10, label='開始')
ax1.plot(target[0], target[1], 'r*', markersize=15, label='目標')
ax1.set_xlabel('X位置 [m]')
ax1.set_ylabel('Y位置 [m]')
ax1.set_title('2D軌道 (障害物なし)')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.axis('equal')

# --- グラフ2: 速度プロファイル ---
ax2 = plt.subplot(2, 3, 2)
time = np.arange(len(x_history_2d)) * dt
speed = np.sqrt(x_history_2d[:, 2]**2 + x_history_2d[:, 3]**2)
ax2.plot(time, speed, 'b-', linewidth=2)
ax2.set_xlabel('時間 [s]')
ax2.set_ylabel('速度 [m/s]')
ax2.set_title('速度プロファイル')
ax2.grid(True, alpha=0.3)

# --- グラフ3: 制御入力 ---
ax3 = plt.subplot(2, 3, 3)
time_u = np.arange(len(u_history_2d)) * dt
ax3.plot(time_u, u_history_2d[:, 0], 'r-', linewidth=2, label='ax')
ax3.plot(time_u, u_history_2d[:, 1], 'b-', linewidth=2, label='ay')
ax3.axhline(y=2.0, color='k', linestyle='--', alpha=0.5)
ax3.axhline(y=-2.0, color='k', linestyle='--', alpha=0.5)
ax3.set_xlabel('時間 [s]')
ax3.set_ylabel('加速度 [m/s²]')
ax3.set_title('制御入力 (障害物なし)')
ax3.legend()
ax3.grid(True, alpha=0.3)

# --- グラフ4: 障害物回避軌道 ---
ax4 = plt.subplot(2, 3, 4)
ax4.plot(x_history_obs[:, 0], x_history_obs[:, 1], 'b-', linewidth=2, label='軌道')
ax4.plot(x_history_obs[0, 0], x_history_obs[0, 1], 'go', markersize=10, label='開始')
ax4.plot(target[0], target[1], 'r*', markersize=15, label='目標')

# 障害物を描画
for obs_x, obs_y, obs_r in obstacles:
    circle = plt.Circle((obs_x, obs_y), obs_r, color='red', alpha=0.3)
    ax4.add_patch(circle)
    circle_margin = plt.Circle((obs_x, obs_y), obs_r + 0.3, 
                               color='red', alpha=0.1, linestyle='--', fill=False)
    ax4.add_patch(circle_margin)

ax4.set_xlabel('X位置 [m]')
ax4.set_ylabel('Y位置 [m]')
ax4.set_title('障害物回避軌道')
ax4.legend()
ax4.grid(True, alpha=0.3)
ax4.axis('equal')
ax4.set_xlim(-0.5, 6)
ax4.set_ylim(-0.5, 6)

# --- グラフ5: コスト履歴 ---
ax5 = plt.subplot(2, 3, 5)
time_cost = np.arange(len(cost_history_2d)) * dt
ax5.plot(time_cost, cost_history_2d, 'b-', linewidth=2, label='障害物なし')
time_cost_obs = np.arange(len(cost_history_obs)) * dt
ax5.plot(time_cost_obs, cost_history_obs, 'r-', linewidth=2, label='障害物あり')
ax5.set_xlabel('時間 [s]')
ax5.set_ylabel('予測コスト')
ax5.set_title('コスト履歴')
ax5.legend()
ax5.grid(True, alpha=0.3)
ax5.set_yscale('log')

# --- グラフ6: 位置誤差 ---
ax6 = plt.subplot(2, 3, 6)
error_2d = np.sqrt((x_history_2d[:, 0] - target[0])**2 + 
                   (x_history_2d[:, 1] - target[1])**2)
error_obs = np.sqrt((x_history_obs[:, 0] - target[0])**2 + 
                    (x_history_obs[:, 1] - target[1])**2)
ax6.plot(time, error_2d, 'b-', linewidth=2, label='障害物なし')
ax6.plot(np.arange(len(x_history_obs)) * dt, error_obs, 'r-', linewidth=2, label='障害物あり')
ax6.set_xlabel('時間 [s]')
ax6.set_ylabel('目標までの距離 [m]')
ax6.set_title('位置誤差')
ax6.legend()
ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('04_mppi_output.png', dpi=150)
print("グラフを '04_mppi_output.png' に保存しました")
plt.show()

print("\n" + "=" * 60)
print("MPPIの特徴:")
print("-" * 60)
print("✓ サンプリングベースで導関数不要")
print("✓ 非線形システムに直接適用可能")
print("✓ 確率的探索でロバスト")
print("✓ 局所最適解からの脱出が容易")
print("✓ 並列化が容易")
print("\n✓ MPPIチュートリアル完了!")
