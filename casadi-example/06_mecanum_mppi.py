"""
4輪メカナムホイールロボットのMPPI制御
A*経路計画 → 数理最適化で平滑化 → MPPI経路追従
"""
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrow, Polygon
from matplotlib.animation import FuncAnimation, FFMpegWriter
from collections import deque
import heapq

# 日本語フォント設定
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Hiragino Sans', 'Yu Gothic', 'Meirio', 'Takao', 'IPAexGothic', 'IPAPGothic']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 70)
print("4輪メカナムホイールロボット: A* + 最適化 + MPPI")
print("=" * 70)

# ============================================================
# 環境設定: 障害物マップ
# ============================================================
GRID_SIZE =120
CELL_SIZE = 0.1  # 各セルは0.1m x 0.1m
MAP_SIZE = GRID_SIZE * CELL_SIZE  # 12m x 12m

# 障害物の定義 (矩形: x,yは矩形の左下にくる
# 左下の点からの幅 [x, y, width, heightした方向])
obstacles_rect = [
    [3.2, 1.2, 4.8, 3.6],
    [0.0, 0.0, 12.2 ,0.2],
    [0.0, 0.0, 0.2 ,12.2],
    [12.0, 0.0, 0.2 ,12.2],
    [0.0, 6.0, 12.2 ,0.2]
]

# 障害物マップの作成
obstacle_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
for ox, oy, w, h in obstacles_rect:
    x_start = int(ox / CELL_SIZE)
    x_end = int((ox + w) / CELL_SIZE)
    y_start = int(oy / CELL_SIZE)
    y_end = int((oy + h) / CELL_SIZE)
    obstacle_map[y_start:y_end, x_start:x_end] = True

# ロボットの半径を考慮した膨張マップの作成
ROBOT_RADIUS = 0.30  # ロボットの半径 [m]（メカナムホイールは少し大きめ）
INFLATION_RADIUS = ROBOT_RADIUS + 0.12  # 安全マージン込み [m]
inflation_cells = int(INFLATION_RADIUS / CELL_SIZE)  # 膨張させるセル数

print(f"\nロボット設定:")
print(f"  ロボット半径: {ROBOT_RADIUS}m")
print(f"  膨張半径: {INFLATION_RADIUS}m")
print(f"  膨張セル数: {inflation_cells}")

# 膨張処理（モルフォロジー膨張）
from scipy.ndimage import binary_dilation
structure = np.ones((2*inflation_cells+1, 2*inflation_cells+1))
inflated_map = binary_dilation(obstacle_map, structure=structure)

print(f"\n環境設定:")
print(f"  マップサイズ: {MAP_SIZE}m x {MAP_SIZE}m")
print(f"  グリッド: {GRID_SIZE} x {GRID_SIZE}")
print(f"  障害物数: {len(obstacles_rect)}")
print(f"  元の障害物セル数: {np.sum(obstacle_map)}")
print(f"  膨張後のセル数: {np.sum(inflated_map)}")

# ============================================================
# A*経路計画アルゴリズム
# ============================================================
def heuristic(a, b):
    """ユークリッド距離ヒューリスティック"""
    return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)

def astar(start, goal, obstacle_map, use_inflated=True):
    """A*アルゴリズムで経路探索
    
    Args:
        start: 開始位置 [x, y]
        goal: 目標位置 [x, y]
        obstacle_map: 障害物マップ（膨張済み推奨）
        use_inflated: 膨張マップを使用するかどうか
    """
    rows, cols = obstacle_map.shape
    
    start_grid = (int(start[1] / CELL_SIZE), int(start[0] / CELL_SIZE))
    goal_grid = (int(goal[1] / CELL_SIZE), int(goal[0] / CELL_SIZE))
    
    if not (0 <= start_grid[0] < rows and 0 <= start_grid[1] < cols):
        return None
    if not (0 <= goal_grid[0] < rows and 0 <= goal_grid[1] < cols):
        return None
    if obstacle_map[start_grid] or obstacle_map[goal_grid]:
        return None
    
    counter = 0
    open_set = [(0, counter, start_grid)]
    counter += 1
    
    came_from = {}
    g_score = {start_grid: 0}
    f_score = {start_grid: heuristic(start_grid, goal_grid)}
    
    neighbors = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
    
    while open_set:
        _, _, current = heapq.heappop(open_set)
        
        if current == goal_grid:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start_grid)
            path.reverse()
            
            path_real = np.array([[p[1] * CELL_SIZE + CELL_SIZE/2, 
                                   p[0] * CELL_SIZE + CELL_SIZE/2] for p in path])
            return path_real
        
        for dy, dx in neighbors:
            neighbor = (current[0] + dy, current[1] + dx)
            
            if not (0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols):
                continue
            
            if obstacle_map[neighbor]:
                continue
            
            if dy != 0 and dx != 0:
                if obstacle_map[current[0] + dy, current[1]] or \
                   obstacle_map[current[0], current[1] + dx]:
                    continue
            
            move_cost = np.sqrt(dy**2 + dx**2)
            tentative_g = g_score[current] + move_cost
            
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal_grid)
                heapq.heappush(open_set, (f_score[neighbor], counter, neighbor))
                counter += 1
    
    return None

# ============================================================
# 経路の数理最適化による平滑化
# ============================================================
def optimize_path(path_raw, obstacles_rect):
    """CasADiで経路を平滑化"""
    n_points = len(path_raw)
    
    opti = ca.Opti()
    path = opti.variable(n_points, 2)
    
    cost = 0
    
    # 滑らかさ
    for i in range(1, n_points - 1):
        accel = path[i+1] - 2*path[i] + path[i-1]
        cost += ca.sumsqr(accel) * 10
    
    # 元の経路からの乖離
    for i in range(n_points):
        diff = path[i, :].T - path_raw[i, :]
        cost += ca.sumsqr(diff) * 1
    
    opti.minimize(cost)
    
    opti.subject_to(path[0, :].T == path_raw[0, :])
    opti.subject_to(path[-1, :].T == path_raw[-1, :])
    
    for i in range(n_points):
        opti.subject_to(opti.bounded(0, path[i, 0], MAP_SIZE))
        opti.subject_to(opti.bounded(0, path[i, 1], MAP_SIZE))
    
    opts = {'ipopt.print_level': 0, 'print_time': 0, 'ipopt.max_iter': 500}
    opti.solver('ipopt', opts)
    opti.set_initial(path, path_raw)
    
    try:
        sol = opti.solve()
        return sol.value(path)
    except:
        print("  警告: 経路最適化失敗、元の経路を使用")
        return path_raw

# ============================================================
# 4輪メカナムホイールロボットの運動学
# ============================================================
def mecanum_dynamics(x, u, dt):
    """
    4輪メカナムホイールロボットの運動学
    
    状態: x = [x, y, theta, vx, vy, omega]
        - (x, y): 位置 [m]
        - theta: 姿勢角 [rad]
        - (vx, vy): ロボット座標系での速度 [m/s]
        - omega: 角速度 [rad/s]
    
    制御入力: u = [ax, ay, alpha]
        - (ax, ay): ロボット座標系での加速度 [m/s^2]
        - alpha: 角加速度 [rad/s^2]
    
    メカナムホイールの特徴:
        - 全方向移動可能（ホロノミック）
        - オムニホイールより高トルク
        - 斜め45度のローラーで構成
        - 前後左右＋回転の同時制御が可能
    
    ホイール配置:
        前左(FL)  前右(FR)
           ＼    ／
           ／    ＼
        後左(RL)  後右(RR)
    
    運動学:
        4つのホイール速度から、ロボットの並進・回転速度が決まる
        FL = vx - vy - L*omega
        FR = vx + vy + L*omega
        RL = vx + vy - L*omega
        RR = vx - vy + L*omega
        
        ここでLはロボット中心から車輪までの距離
    """
    x_next = x.copy()
    
    # 簡略化: オムニホイールと同様の運動モデル
    # 実際のメカナムは各ホイールの速度制約があるが、ここでは理想的な動作を仮定
    
    # ロボット座標系の速度を更新
    x_next[3] = x[3] + u[0] * dt  # vx
    x_next[4] = x[4] + u[1] * dt  # vy
    x_next[5] = x[5] + u[2] * dt  # omega
    
    # 速度制約（メカナムの物理的制約）
    v_max = 3.5  # 最大速度 [m/s]
    omega_max = 2.0  # 最大角速度 [rad/s]
    
    speed = np.sqrt(x_next[3]**2 + x_next[4]**2)
    if speed > v_max:
        x_next[3] *= v_max / speed
        x_next[4] *= v_max / speed
    
    if abs(x_next[5]) > omega_max:
        x_next[5] = np.sign(x_next[5]) * omega_max
    
    # グローバル座標系での位置を更新
    cos_theta = np.cos(x[2])
    sin_theta = np.sin(x[2])
    
    vx_global = cos_theta * x_next[3] - sin_theta * x_next[4]
    vy_global = sin_theta * x_next[3] + cos_theta * x_next[4]
    
    x_next[0] = x[0] + vx_global * dt
    x_next[1] = x[1] + vy_global * dt
    x_next[2] = x[2] + x_next[5] * dt
    
    # 姿勢角を[-π, π]に正規化
    x_next[2] = np.arctan2(np.sin(x_next[2]), np.cos(x_next[2]))
    
    return x_next

# ============================================================
# MPPI制御器（メカナム用）
# ============================================================
class MecanumMPPI:
    def __init__(self, dynamics, horizon, num_samples, lambda_param, 
                 sigma, dt, obstacles_rect, inflated_map=None, cell_size=0.1):
        self.dynamics = dynamics
        self.H = horizon
        self.K = num_samples
        self.lambda_ = lambda_param
        self.sigma = sigma
        self.dt = dt
        self.obstacles = obstacles_rect
        self.inflated_map = inflated_map
        self.cell_size = cell_size
        
        self.U = np.zeros((self.H, 3))
        
        # メカナムの制約（オムニより厳しい）
        self.u_max = np.array([1.5, 1.5, 0.8])
        self.u_min = -self.u_max
    
    def cost_function(self, x, u, target_state):
        """コスト関数（メカナム特化）"""
        # 位置誤差（強化）
        pos_error = np.array([x[0] - target_state[0], x[1] - target_state[1]])
        pos_cost = 120 * np.sum(pos_error**2)
        
        # 姿勢誤差（進行方向を向くように）
        theta_error = x[2] - target_state[2]
        theta_error = np.arctan2(np.sin(theta_error), np.cos(theta_error))
        theta_cost = 15 * theta_error**2
        
        # 速度誤差
        vel_error = np.array([x[3] - target_state[3], x[4] - target_state[4]])
        vel_cost = 4 * np.sum(vel_error**2)
        
        # 制御入力コスト
        control_cost = 0.05 * np.sum(u**2)
        
        # 横移動ペナルティ（メカナムは前後移動が得意）
        lateral_penalty = 0.5 * x[4]**2
        
        # 障害物回避コスト（膨張マップベース）
        obstacle_cost = 0
        if self.inflated_map is not None:
            # ロボット位置をグリッド座標に変換
            grid_x = int(x[0] / self.cell_size)
            grid_y = int(x[1] / self.cell_size)
            
            # グリッド範囲内かチェック
            # inflated_map.shape = (rows, cols) = (y_size, x_size)
            if 0 <= grid_x < self.inflated_map.shape[1] and 0 <= grid_y < self.inflated_map.shape[0]:
                # 膨張領域にいる場合、非常に大きなコスト
                if self.inflated_map[grid_y, grid_x]:
                    obstacle_cost = 1200
                else:
                    # 周辺の膨張領域への近さに応じたコスト
                    check_radius = 5  # 5セル先まで確認
                    min_dist_to_obstacle = float('inf')
                    for dy in range(-check_radius, check_radius+1):
                        for dx in range(-check_radius, check_radius+1):
                            check_x = grid_x + dx
                            check_y = grid_y + dy
                            if (0 <= check_x < self.inflated_map.shape[1] and 
                                0 <= check_y < self.inflated_map.shape[0]):
                                if self.inflated_map[check_y, check_x]:
                                    dist = np.sqrt(dx**2 + dy**2) * self.cell_size
                                    min_dist_to_obstacle = min(min_dist_to_obstacle, dist)
                    
                    if min_dist_to_obstacle < 0.9:
                        obstacle_cost = 180 * np.exp(-4 * min_dist_to_obstacle)
        
        return pos_cost + theta_cost + vel_cost + control_cost + lateral_penalty + obstacle_cost
    
    def rollout(self, x0, U_noisy, target_trajectory, start_idx):
        """軌道ロールアウト（ゴール到達時の速度制約付き）"""
        x = x0.copy()
        total_cost = 0
        
        # ゴール位置
        goal_pos = target_trajectory[-1, :2]
        
        for t in range(self.H):
            traj_idx = min(start_idx + t, len(target_trajectory) - 1)
            target_state = target_trajectory[traj_idx]
            
            cost_t = self.cost_function(x, U_noisy[t], target_state)
            
            # ゴール近傍での速度ペナルティ
            dist_to_goal = np.linalg.norm(x[:2] - goal_pos)
            if dist_to_goal < 1.0:  # ゴールから1m以内
                speed = np.sqrt(x[3]**2 + x[4]**2)
                # 距離に応じて目標速度を減少
                target_speed = max(0, dist_to_goal * 0.5)  # 線形減速
                speed_penalty = 100 * (speed - target_speed)**2
                cost_t += speed_penalty
            
            total_cost += cost_t
            
            x = self.dynamics(x, U_noisy[t], self.dt)
        
        # 終端コスト
        traj_idx = min(start_idx + self.H, len(target_trajectory) - 1)
        target_state = target_trajectory[traj_idx]
        terminal_cost = self.cost_function(x, np.zeros(3), target_state) * 2.5
        
        # 終端での速度ペナルティ（より強い制約）
        dist_to_goal = np.linalg.norm(x[:2] - goal_pos)
        if dist_to_goal < 0.5:
            speed = np.sqrt(x[3]**2 + x[4]**2)
            terminal_cost += 200 * speed**2  # 速度を強制的にゼロに
        
        total_cost += terminal_cost
        
        return total_cost
    
    def compute_control(self, x0, target_trajectory, current_idx):
        """制御入力計算（ゴール到達時の減速制約付き）"""
        epsilon = np.random.normal(0, self.sigma, (self.K, self.H, 3))
        
        # ゴールまでの距離を計算
        goal_pos = target_trajectory[-1, :2]
        dist_to_goal = np.linalg.norm(x0[:2] - goal_pos)
        
        costs = np.zeros(self.K)
        
        for k in range(self.K):
            U_noisy = self.U + epsilon[k]
            U_noisy = np.clip(U_noisy, self.u_min, self.u_max)
            costs[k] = self.rollout(x0, U_noisy, target_trajectory, current_idx)
        
        min_cost = np.min(costs)
        exp_costs = np.exp(-(costs - min_cost) / self.lambda_)
        weights = exp_costs / np.sum(exp_costs)
        
        for t in range(self.H):
            weighted_noise = np.sum(weights[:, np.newaxis] * epsilon[:, t, :], axis=0)
            self.U[t] += weighted_noise
            self.U[t] = np.clip(self.U[t], self.u_min, self.u_max)
        
        u_opt = self.U[0].copy()
        
        self.U[:-1] = self.U[1:]
        self.U[-1] = 0
        
        return u_opt, min_cost

# ============================================================
# メイン実行
# ============================================================
print("\n" + "=" * 70)
print("ステップ1: A*経路計画")
print("=" * 70)

start_pos = np.array([1.0, 1.0])
goal_pos = np.array([10.0, 1.0])

# 膨張マップを使って経路探索（ロボットの衝突を考慮）
path_raw = astar(start_pos, goal_pos, inflated_map)

if path_raw is None:
    print("エラー: 経路が見つかりませんでした")
    exit(1)

print(f"A*経路生成完了: {len(path_raw)}点")

# ============================================================
print("\n" + "=" * 70)
print("ステップ2: 経路の最適化（平滑化）")
print("=" * 70)

step = max(1, len(path_raw) // 30)
path_sampled = path_raw[::step]
if not np.allclose(path_sampled[-1], path_raw[-1]):
    path_sampled = np.vstack([path_sampled, path_raw[-1]])

print(f"サンプリング後: {len(path_sampled)}点")
print("最適化実行中...")

path_optimized = optimize_path(path_sampled, obstacles_rect)
print("経路最適化完了")

# 目標軌道作成
# [x, y, theta, vx_robot, vy_robot, omega]
target_trajectory = []
v_desired = 5.9  # 目標速度 [m/s] (高速化)

for i in range(len(path_optimized)):
    if i < len(path_optimized) - 1:
        dx = path_optimized[i+1, 0] - path_optimized[i, 0]
        dy = path_optimized[i+1, 1] - path_optimized[i, 1]
        theta_target = np.arctan2(dy, dx)
        
        # メカナムは前後移動が得意
        vx_robot = v_desired
        vy_robot = 0.0
    else:
        theta_target = target_trajectory[-1][2] if target_trajectory else 0
        vx_robot, vy_robot = 0, 0
    
    target_trajectory.append([path_optimized[i, 0], path_optimized[i, 1], 
                             theta_target, vx_robot, vy_robot, 0.0])

target_trajectory = np.array(target_trajectory)

# ============================================================
print("\n" + "=" * 70)
print("ステップ3: MPPI経路追従シミュレーション")
print("=" * 70)

mppi = MecanumMPPI(
    dynamics=mecanum_dynamics,
    horizon=15,
    num_samples=120,
    lambda_param=1.2,
    sigma=np.array([0.7, 0.7, 0.25]),
    dt=0.1,
    obstacles_rect=obstacles_rect,
    inflated_map=inflated_map,
    cell_size=CELL_SIZE
)

x_current = np.array([start_pos[0], start_pos[1], 0.0, 0.0, 0.0, 0.0])

x_history = [x_current.copy()]
u_history = []
cost_history = []
wheel_speeds_history = []

T_sim = 200
current_idx = 0

print("シミュレーション開始...")

for t in range(T_sim):
    # 目標軌道上のインデックスを管理
    search_start = max(0, current_idx - 5)
    search_end = min(len(target_trajectory), current_idx + 20)
    if search_end > search_start:
        distances = np.linalg.norm(target_trajectory[search_start:search_end, :2] - x_current[:2], axis=1)
        current_idx = search_start + np.argmin(distances)
    
    if current_idx >= len(target_trajectory) - 5:
        current_idx = len(target_trajectory) - 5
    
    goal_dist = np.linalg.norm(x_current[:2] - goal_pos)
    if goal_dist < 0.3:
        print(f"ゴール到達! (t={t})")
        break
    
    u_opt, cost = mppi.compute_control(x_current, target_trajectory, current_idx)
    
    x_current = mecanum_dynamics(x_current, u_opt, mppi.dt)
    
    # メカナムホイールの各輪速度を計算（可視化用）
    L = 0.35  # ロボット中心から車輪までの距離 [m]
    vx, vy, omega = x_current[3], x_current[4], x_current[5]
    wheel_fl = vx - vy - L * omega
    wheel_fr = vx + vy + L * omega
    wheel_rl = vx + vy - L * omega
    wheel_rr = vx - vy + L * omega
    wheel_speeds_history.append([wheel_fl, wheel_fr, wheel_rl, wheel_rr])
    
    x_history.append(x_current.copy())
    u_history.append(u_opt)
    cost_history.append(cost)
    
    if t % 20 == 0:
        print(f"  t={t}: 位置=({x_current[0]:.2f}, {x_current[1]:.2f}), "
              f"ゴールまで={goal_dist:.2f}m")

x_history = np.array(x_history)
u_history = np.array(u_history)
wheel_speeds_history = np.array(wheel_speeds_history)

print(f"\n最終位置: ({x_history[-1, 0]:.2f}, {x_history[-1, 1]:.2f})")
print(f"ゴール: ({goal_pos[0]:.2f}, {goal_pos[1]:.2f})")
print(f"誤差: {np.linalg.norm(x_history[-1, :2] - goal_pos):.3f}m")

# ============================================================
print("\n" + "=" * 70)
print("可視化")
print("=" * 70)

fig = plt.figure(figsize=(18, 12))

# --- グラフ1: 経路比較 ---
ax1 = plt.subplot(2, 3, 1)

# 膨張マップを背景に表示
ax1.imshow(inflated_map, origin='lower', extent=[0, MAP_SIZE, 0, MAP_SIZE],
          cmap='Reds', alpha=0.2, interpolation='nearest')

# 元の障害物
for ox, oy, w, h in obstacles_rect:
    rect = Rectangle((ox, oy), w, h, linewidth=1, 
                     edgecolor='black', facecolor='gray', alpha=0.7)
    ax1.add_patch(rect)

# ロボットの大きさを示す円（スタート位置）
robot_circle = Circle((start_pos[0], start_pos[1]), ROBOT_RADIUS, 
                      edgecolor='green', facecolor='none', linewidth=2, 
                      linestyle='--', label=f'ロボット半径({ROBOT_RADIUS}m)')
ax1.add_patch(robot_circle)

ax1.plot(path_raw[:, 0], path_raw[:, 1], 'c--', linewidth=1, alpha=0.5, label='A*生経路')
ax1.plot(path_optimized[:, 0], path_optimized[:, 1], 'b-', linewidth=2, label='最適化経路')
ax1.plot(x_history[:, 0], x_history[:, 1], 'r-', linewidth=2.5, label='実際の軌道')

# ロボットの向きを矢印で表示（数点）
arrow_step = max(1, len(x_history) // 15)
for i in range(0, len(x_history), arrow_step):
    x, y, theta = x_history[i, 0], x_history[i, 1], x_history[i, 2]
    dx = 0.3 * np.cos(theta)
    dy = 0.3 * np.sin(theta)
    ax1.arrow(x, y, dx, dy, head_width=0.15, head_length=0.1, 
             fc='orange', ec='orange', alpha=0.6)

ax1.plot(start_pos[0], start_pos[1], 'go', markersize=15, label='スタート')
ax1.plot(goal_pos[0], goal_pos[1], 'r*', markersize=20, label='ゴール')

ax1.set_xlabel('X [m]')
ax1.set_ylabel('Y [m]')
ax1.set_title('4輪メカナム: 経路計画と追従')
ax1.legend(loc='upper left')
ax1.grid(True, alpha=0.3)
ax1.axis('equal')
ax1.set_xlim(-0.5, MAP_SIZE + 0.5)
ax1.set_ylim(-0.5, MAP_SIZE + 0.5)

# --- グラフ2: 姿勢角 ---
ax2 = plt.subplot(2, 3, 2)
time = np.arange(len(x_history)) * mppi.dt
ax2.plot(time, np.rad2deg(x_history[:, 2]), 'b-', linewidth=2)
ax2.set_xlabel('時間 [s]')
ax2.set_ylabel('姿勢角 [度]')
ax2.set_title('ロボットの姿勢角')
ax2.grid(True, alpha=0.3)

# --- グラフ3: 速度成分 ---
ax3 = plt.subplot(2, 3, 3)
ax3.plot(time, x_history[:, 3], 'r-', linewidth=2, label='vx (前後)')
ax3.plot(time, x_history[:, 4], 'b-', linewidth=2, label='vy (横)')
ax3.plot(time, x_history[:, 5], 'g-', linewidth=2, label='omega (回転)')
ax3.set_xlabel('時間 [s]')
ax3.set_ylabel('速度')
ax3.set_title('速度成分 (ロボット座標系)')
ax3.legend()
ax3.grid(True, alpha=0.3)

# --- グラフ4: メカナムホイール速度 ---
ax4 = plt.subplot(2, 3, 4)
time_w = np.arange(len(wheel_speeds_history)) * mppi.dt
ax4.plot(time_w, wheel_speeds_history[:, 0], 'r-', linewidth=2, label='前左 (FL)')
ax4.plot(time_w, wheel_speeds_history[:, 1], 'b-', linewidth=2, label='前右 (FR)')
ax4.plot(time_w, wheel_speeds_history[:, 2], 'g-', linewidth=2, label='後左 (RL)')
ax4.plot(time_w, wheel_speeds_history[:, 3], 'm-', linewidth=2, label='後右 (RR)')
ax4.set_xlabel('時間 [s]')
ax4.set_ylabel('ホイール速度 [m/s]')
ax4.set_title('4輪の速度プロファイル')
ax4.legend(loc='upper right', fontsize=9)
ax4.grid(True, alpha=0.3)

# --- グラフ5: 制御入力 ---
ax5 = plt.subplot(2, 3, 5)
time_u = np.arange(len(u_history)) * mppi.dt
ax5.plot(time_u, u_history[:, 0], 'r-', linewidth=2, label='ax')
ax5.plot(time_u, u_history[:, 1], 'b-', linewidth=2, label='ay')
ax5.plot(time_u, u_history[:, 2], 'g-', linewidth=2, label='alpha')
ax5.set_xlabel('時間 [s]')
ax5.set_ylabel('制御入力')
ax5.set_title('制御入力 (加速度)')
ax5.legend()
ax5.grid(True, alpha=0.3)

# --- グラフ6: メカナムホイール配置図 ---
ax6 = plt.subplot(2, 3, 6)
ax6.set_xlim(-1.5, 1.5)
ax6.set_ylim(-1.5, 1.5)
ax6.set_aspect('equal')

# ロボット本体
robot_rect = Rectangle((-0.5, -0.4), 1.0, 0.8, linewidth=2, 
                       edgecolor='blue', facecolor='lightblue', alpha=0.5)
ax6.add_patch(robot_rect)

# ホイール位置と向き
wheel_positions = {
    'FL': (-0.4, 0.3, 45),   # 前左
    'FR': (0.4, 0.3, -45),   # 前右
    'RL': (-0.4, -0.3, -45), # 後左
    'RR': (0.4, -0.3, 45)    # 後右
}

for name, (wx, wy, angle) in wheel_positions.items():
    # ホイール
    wheel = Rectangle((wx-0.1, wy-0.15), 0.2, 0.3, 
                     linewidth=2, edgecolor='black', facecolor='gray')
    t = plt.matplotlib.transforms.Affine2D().rotate_deg_around(wx, wy, angle) + ax6.transData
    wheel.set_transform(t)
    ax6.add_patch(wheel)
    
    # ローラー方向（45度斜め）
    roller_len = 0.25
    rx = roller_len * np.cos(np.deg2rad(angle))
    ry = roller_len * np.sin(np.deg2rad(angle))
    ax6.arrow(wx, wy, rx, ry, head_width=0.08, head_length=0.05,
             fc='red', ec='red', linewidth=2, alpha=0.7)
    
    # ラベル
    ax6.text(wx, wy - 0.5, name, ha='center', fontsize=10, weight='bold')

# 前方向の矢印
ax6.arrow(0, 0, 0, 0.8, head_width=0.15, head_length=0.1,
         fc='green', ec='green', linewidth=3)
ax6.text(0, 1.0, '前', ha='center', fontsize=12, weight='bold', color='green')

ax6.set_xlabel('X [m]')
ax6.set_ylabel('Y [m]')
ax6.set_title('メカナムホイール配置\n（ローラー角度=45°）')
ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('06_mecanum_mppi_output.png', dpi=150)
print("グラフを '06_mecanum_mppi_output.png' に保存しました")
plt.close()

# ============================================================
# アニメーション作成
# ============================================================
print("\n" + "=" * 70)
print("アニメーション作成")
print("=" * 70)

fig_anim = plt.figure(figsize=(14, 7))
gs = fig_anim.add_gridspec(1, 2, width_ratios=[1.5, 1])
ax_main = fig_anim.add_subplot(gs[0])
ax_wheel = fig_anim.add_subplot(gs[1])

def init_animation():
    ax_main.clear()
    ax_wheel.clear()
    return []

def animate(frame):
    ax_main.clear()
    ax_wheel.clear()
    
    # === メインプロット ===
    # 膨張マップ
    ax_main.imshow(inflated_map, origin='lower', extent=[0, MAP_SIZE, 0, MAP_SIZE],
                   cmap='Reds', alpha=0.2, interpolation='nearest')
    
    # 障害物
    for ox, oy, w, h in obstacles_rect:
        rect = Rectangle((ox, oy), w, h, linewidth=1, 
                         edgecolor='black', facecolor='gray', alpha=0.7)
        ax_main.add_patch(rect)
    
    # 経路
    ax_main.plot(path_optimized[:, 0], path_optimized[:, 1], 'r-', 
                linewidth=2, alpha=0.5, label='最適化経路')
    ax_main.plot(x_history[:frame+1, 0], x_history[:frame+1, 1], 'b-', 
                linewidth=2, label='実際の軌道')
    
    # スタートとゴール
    ax_main.plot(start_pos[0], start_pos[1], 'go', markersize=12, 
                markerfacecolor='green', label='スタート')
    ax_main.plot(goal_pos[0], goal_pos[1], 'r*', markersize=20, 
                markerfacecolor='red', label='ゴール')
    
    # 現在のロボット
    x_t = x_history[frame, 0]
    y_t = x_history[frame, 1]
    theta_t = x_history[frame, 2]
    
    # ロボット本体（矩形）
    robot_length = 0.5
    robot_width = 0.4
    corners = np.array([
        [-robot_length/2, -robot_width/2],
        [robot_length/2, -robot_width/2],
        [robot_length/2, robot_width/2],
        [-robot_length/2, robot_width/2]
    ])
    
    # 回転
    R = np.array([[np.cos(theta_t), -np.sin(theta_t)],
                  [np.sin(theta_t), np.cos(theta_t)]])
    corners_rot = (R @ corners.T).T + np.array([x_t, y_t])
    
    from matplotlib.patches import Polygon
    robot_poly = Polygon(corners_rot, edgecolor='blue', facecolor='cyan', 
                        alpha=0.3, linewidth=2)
    ax_main.add_patch(robot_poly)
    
    # 向き矢印
    arrow_len = 0.4
    ax_main.arrow(x_t, y_t, arrow_len*np.cos(theta_t), arrow_len*np.sin(theta_t),
                 head_width=0.15, head_length=0.1, fc='blue', ec='blue', linewidth=2)
    
    # メカナムホイール表示
    wheel_positions = np.array([
        [robot_length/2, robot_width/2],   # FL
        [robot_length/2, -robot_width/2],  # FR
        [-robot_length/2, -robot_width/2], # RL
        [-robot_length/2, robot_width/2]   # RR
    ])
    
    wheel_angles = [np.pi/4, -np.pi/4, -np.pi/4, np.pi/4]  # 45度配置
    
    for i, (wp, wa) in enumerate(zip(wheel_positions, wheel_angles)):
        wp_rot = (R @ wp) + np.array([x_t, y_t])
        
        # 車輪の矩形
        wheel_w = 0.06
        wheel_h = 0.12
        wheel_corners = np.array([
            [-wheel_h/2, -wheel_w/2],
            [wheel_h/2, -wheel_w/2],
            [wheel_h/2, wheel_w/2],
            [-wheel_h/2, wheel_w/2]
        ])
        
        Rw = np.array([[np.cos(theta_t + wa), -np.sin(theta_t + wa)],
                       [np.sin(theta_t + wa), np.cos(theta_t + wa)]])
        wheel_corners_rot = (Rw @ wheel_corners.T).T + wp_rot
        
        wheel_poly = Polygon(wheel_corners_rot, edgecolor='black', 
                           facecolor='black', alpha=0.7, linewidth=1)
        ax_main.add_patch(wheel_poly)
    
    # 情報表示
    time_text = f't = {frame * mppi.dt:.1f}s'
    pos_text = f'位置: ({x_t:.2f}, {y_t:.2f})'
    theta_text = f'姿勢: {np.rad2deg(theta_t):.1f}°'
    goal_dist = np.linalg.norm(np.array([x_t, y_t]) - goal_pos)
    dist_text = f'ゴールまで: {goal_dist:.2f}m'
    
    info_text = f'{time_text}\n{pos_text}\n{theta_text}\n{dist_text}'
    ax_main.text(0.5, 9.2, info_text, fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax_main.set_xlim(0, MAP_SIZE)
    ax_main.set_ylim(0, MAP_SIZE)
    ax_main.set_aspect('equal')
    ax_main.grid(True, alpha=0.3)
    ax_main.set_xlabel('X [m]', fontsize=12)
    ax_main.set_ylabel('Y [m]', fontsize=12)
    ax_main.set_title('4輪メカナムホイール MPPI制御', fontsize=14, fontweight='bold')
    ax_main.legend(loc='upper left', fontsize=9)
    
    # === 車輪速度プロット ===
    if frame > 0 and len(wheel_speeds_history) > 0:
        time_vec = np.arange(min(frame+1, len(wheel_speeds_history))) * mppi.dt
        ws_data = wheel_speeds_history[:min(frame+1, len(wheel_speeds_history))]
        
        ax_wheel.plot(time_vec, ws_data[:, 0], 'r-', linewidth=2, label='FL')
        ax_wheel.plot(time_vec, ws_data[:, 1], 'g-', linewidth=2, label='FR')
        ax_wheel.plot(time_vec, ws_data[:, 2], 'b-', linewidth=2, label='RL')
        ax_wheel.plot(time_vec, ws_data[:, 3], 'm-', linewidth=2, label='RR')
        
        ax_wheel.set_xlabel('時間 [s]', fontsize=12)
        ax_wheel.set_ylabel('車輪速度 [rad/s]', fontsize=12)
        ax_wheel.set_title('メカナム車輪速度', fontsize=12, fontweight='bold')
        ax_wheel.legend(loc='best', fontsize=9)
        ax_wheel.grid(True, alpha=0.3)
        ax_wheel.set_xlim(0, len(x_history) * mppi.dt)
    
    return []

# アニメーション作成（実時間と同期）
print("アニメーション作成中...")

# フレームレート設定（実時間と同期）
fps_realtime = 1.0 / mppi.dt  # 10 fps
playback_speed = 1.0  # 1.0=実時間, 2.0=2倍速, 0.5=スロー

fps = fps_realtime * playback_speed
interval_ms = 1000.0 / fps

frames = range(0, len(x_history))

print(f"  シミュレーションdt: {mppi.dt}秒")
print(f"  総フレーム数: {len(x_history)}")
print(f"  実時間: {len(x_history) * mppi.dt:.1f}秒")
print(f"  再生速度: {playback_speed}x")
print(f"  FPS: {fps:.1f}")
print(f"  動画時間: {len(x_history) / fps:.1f}秒")

anim = FuncAnimation(fig_anim, animate, init_func=init_animation,
                    frames=frames, interval=interval_ms, blit=False, repeat=True)

# MP4として保存
try:
    anim.save('06_mecanum_mppi_animation.mp4', writer='ffmpeg', fps=int(fps), dpi=100)
    print(f"\nアニメーション保存完了: 06_mecanum_mppi_animation.mp4")
    print(f"  動画時間 = シミュレーション時間 = {len(x_history) * mppi.dt:.1f}秒")
except Exception as e:
    print(f"MP4保存失敗 (ffmpegが必要): {e}")
    try:
        # GIFとして保存（低fps）
        anim.save('06_mecanum_mppi_animation.gif', writer='pillow', fps=int(min(fps, 10)))
        print(f"\nアニメーション保存完了: 06_mecanum_mppi_animation.gif")
    except Exception as e2:
        print(f"GIF保存も失敗: {e2}")

plt.close()

print("\n" + "=" * 70)
print("4輪メカナムホイールの特徴:")
print("=" * 70)
print("✓ 全方向移動可能（ホロノミック）")
print("✓ 45度のローラーで斜め方向の力を生成")
print("✓ オムニより高トルク・高荷重対応")
print("✓ 4輪独立制御で複雑な動作が可能")
print("✓ 前後移動が最も効率的")
print("\n✓ シミュレーション完了!")
