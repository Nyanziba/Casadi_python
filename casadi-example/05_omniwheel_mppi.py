"""
4輪オムニホイールロボットのMPPI制御
A*経路計画 → 数理最適化で平滑化 → MPPI経路追従
"""
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.animation import FuncAnimation, FFMpegWriter
from collections import deque
import heapq

# 日本語フォント設定
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Hiragino Sans', 'Yu Gothic', 'Meirio', 'Takao', 'IPAexGothic', 'IPAPGothic']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 70)
print("4輪オムニホイールロボット: A* + 最適化 + MPPI")
print("=" * 70)

# ============================================================
# 環境設定: 障害物マップ
# ============================================================
GRID_SIZE = 50
CELL_SIZE = 0.2  # 各セルは0.2m x 0.2m
MAP_SIZE = GRID_SIZE * CELL_SIZE  # 10m x 10m

# 障害物の定義 (矩形: [x, y, width, height])
obstacles_rect = [
    [2.0, 2.0, 1.5, 1.0],
    [5.0, 1.0, 1.0, 2.5],
    [3.0, 6.0, 1.0, 1.5],
    [7.0, 4.0, 1.2, 2.0],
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
ROBOT_RADIUS = 0.8  # ロボットの半径 [m]（オムニホイールの場合）
INFLATION_RADIUS = ROBOT_RADIUS + 0.1  # 安全マージン込み [m]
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
    
    # スタートとゴールをグリッド座標に変換
    start_grid = (int(start[1] / CELL_SIZE), int(start[0] / CELL_SIZE))
    goal_grid = (int(goal[1] / CELL_SIZE), int(goal[0] / CELL_SIZE))
    
    # 範囲チェック
    if not (0 <= start_grid[0] < rows and 0 <= start_grid[1] < cols):
        return None
    if not (0 <= goal_grid[0] < rows and 0 <= goal_grid[1] < cols):
        return None
    if obstacle_map[start_grid] or obstacle_map[goal_grid]:
        return None
    
    # 優先度キュー: (f_score, counter, current)
    counter = 0
    open_set = [(0, counter, start_grid)]
    counter += 1
    
    came_from = {}
    g_score = {start_grid: 0}
    f_score = {start_grid: heuristic(start_grid, goal_grid)}
    
    # 8方向移動
    neighbors = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
    
    while open_set:
        _, _, current = heapq.heappop(open_set)
        
        if current == goal_grid:
            # 経路を再構築
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start_grid)
            path.reverse()
            
            # 実座標に変換
            path_real = np.array([[p[1] * CELL_SIZE + CELL_SIZE/2, 
                                   p[0] * CELL_SIZE + CELL_SIZE/2] for p in path])
            return path_real
        
        for dy, dx in neighbors:
            neighbor = (current[0] + dy, current[1] + dx)
            
            # 範囲チェック
            if not (0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols):
                continue
            
            # 障害物チェック
            if obstacle_map[neighbor]:
                continue
            
            # 斜め移動の場合、隣接セルもチェック
            if dy != 0 and dx != 0:
                if obstacle_map[current[0] + dy, current[1]] or \
                   obstacle_map[current[0], current[1] + dx]:
                    continue
            
            # コスト計算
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
    
    # 最適化問題の設定
    opti = ca.Opti()
    
    # 決定変数: 経路上の各点の座標
    path = opti.variable(n_points, 2)
    
    # コスト関数
    cost = 0
    
    # 1. 滑らかさ: 加速度の2乗和を最小化
    for i in range(1, n_points - 1):
        accel = path[i+1] - 2*path[i] + path[i-1]
        cost += ca.sumsqr(accel) * 10
    
    # 元の経路からの乖離を抑制
    for i in range(n_points):
        diff = path[i, :].T - path_raw[i, :]
        cost += ca.sumsqr(diff) * 1
    
    opti.minimize(cost)
    
    # 制約: 始点と終点を固定
    opti.subject_to(path[0, :].T == path_raw[0, :])
    opti.subject_to(path[-1, :].T == path_raw[-1, :])
    
    # 制約: 障害物回避（矩形障害物）
    margin = 0.5  # 安全マージン
    for i in range(n_points):
        for ox, oy, w, h in obstacles_rect:
            # 矩形の外側にいる制約（論理OR → 複数の不等式制約）
            # 少なくとも1つの方向で矩形から離れている必要がある
            # ここでは簡略化のため、大きなペナルティで対応
            pass  # 厳密な障害物回避は複雑なため、後のMPPIで対応
    
    # 範囲制約
    for i in range(n_points):
        opti.subject_to(opti.bounded(0, path[i, 0], MAP_SIZE))
        opti.subject_to(opti.bounded(0, path[i, 1], MAP_SIZE))
    
    # ソルバー設定
    opts = {
        'ipopt.print_level': 0,
        'print_time': 0,
        'ipopt.max_iter': 500
    }
    opti.solver('ipopt', opts)
    
    # 初期値設定
    opti.set_initial(path, path_raw)
    
    # 最適化実行
    try:
        sol = opti.solve()
        optimized_path = sol.value(path)
        return optimized_path
    except:
        print("  警告: 経路最適化失敗、元の経路を使用")
        return path_raw

# ============================================================
# 4輪オムニホイールロボットの運動学
# ============================================================
def omniwheel_dynamics(x, u, dt):
    """
    4輪オムニホイールロボットの運動学
    
    状態: x = [x, y, theta, vx, vy, omega]
        - (x, y): 位置 [m]
        - theta: 姿勢角 [rad]
        - (vx, vy): ロボット座標系での速度 [m/s]
        - omega: 角速度 [rad/s]
    
    制御入力: u = [ax, ay, alpha]
        - (ax, ay): ロボット座標系での加速度 [m/s^2]
        - alpha: 角加速度 [rad/s^2]
    
    オムニホイールの特徴:
        - 全方向移動可能（ホロノミック）
        - 横移動が自由
        - 回転しながら任意方向に移動可能
    """
    # 速度制限
    v_max = 1.5  # 最大速度 [m/s]
    omega_max = 2.0  # 最大角速度 [rad/s]
    
    x_next = x.copy()
    
    # ロボット座標系の速度を更新
    x_next[3] = x[3] + u[0] * dt  # vx
    x_next[4] = x[4] + u[1] * dt  # vy
    x_next[5] = x[5] + u[2] * dt  # omega
    
    # 速度制限を適用
    speed = np.sqrt(x_next[3]**2 + x_next[4]**2)
    if speed > v_max:
        x_next[3] *= v_max / speed
        x_next[4] *= v_max / speed
    
    if abs(x_next[5]) > omega_max:
        x_next[5] = np.sign(x_next[5]) * omega_max
    
    # グローバル座標系での位置を更新
    cos_theta = np.cos(x[2])
    sin_theta = np.sin(x[2])
    
    # ロボット座標系からグローバル座標系への変換
    vx_global = cos_theta * x_next[3] - sin_theta * x_next[4]
    vy_global = sin_theta * x_next[3] + cos_theta * x_next[4]
    
    x_next[0] = x[0] + vx_global * dt  # x
    x_next[1] = x[1] + vy_global * dt  # y
    x_next[2] = x[2] + x_next[5] * dt  # theta
    
    return x_next

# ============================================================
# MPPI制御器（オムニホイール用）
# ============================================================
class OmniwheelMPPI:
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
        
        # 制御入力系列の初期化 [ax, ay, alpha]
        self.U = np.zeros((self.H, 3))
        
        # 制御制約
        self.u_max = np.array([2.0, 2.0, 1.0])  # [ax, ay, alpha]の最大値
        self.u_min = -self.u_max
    
    def cost_function(self, x, u, target_state):
        """コスト関数"""
        # 位置誤差コスト（強化）
        pos_error = np.array([x[0] - target_state[0], x[1] - target_state[1]])
        pos_cost = 100 * np.sum(pos_error**2)
        
        # 姿勢誤差コスト（中程度）
        theta_error = x[2] - target_state[2]
        theta_error = np.arctan2(np.sin(theta_error), np.cos(theta_error))  # [-pi, pi]に正規化
        theta_cost = 10 * theta_error**2
        
        # 速度コスト（目標速度に近づける）
        vel_error = np.array([x[3] - target_state[3], x[4] - target_state[4]])
        vel_cost = 3 * np.sum(vel_error**2)
        
        # 制御入力コスト
        control_cost = 0.05 * np.sum(u**2)
        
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
                    obstacle_cost = 1000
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
                    
                    if min_dist_to_obstacle < 0.8:
                        obstacle_cost = 150 * np.exp(-4 * min_dist_to_obstacle)
        
        return pos_cost + theta_cost + vel_cost + control_cost + obstacle_cost
    
    def rollout(self, x0, U_noisy, target_trajectory, start_idx):
        """軌道をロールアウトしてコストを計算（ゴール到達時の速度制約付き）"""
        x = x0.copy()
        total_cost = 0
        
        # ゴール位置
        goal_pos = target_trajectory[-1, :2]
        
        for t in range(self.H):
            # 目標状態の取得
            traj_idx = min(start_idx + t, len(target_trajectory) - 1)
            target_state = target_trajectory[traj_idx]
            
            # コスト計算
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
            
            # 状態更新
            x = self.dynamics(x, U_noisy[t], self.dt)
        
        # 終端コスト
        traj_idx = min(start_idx + self.H, len(target_trajectory) - 1)
        target_state = target_trajectory[traj_idx]
        terminal_cost = self.cost_function(x, np.zeros(3), target_state) * 2
        
        # 終端での速度ペナルティ（より強い制約）
        dist_to_goal = np.linalg.norm(x[:2] - goal_pos)
        if dist_to_goal < 0.5:
            speed = np.sqrt(x[3]**2 + x[4]**2)
            terminal_cost += 200 * speed**2  # 速度を強制的にゼロに
        
        total_cost += terminal_cost
        
        return total_cost
    
    def compute_control(self, x0, target_trajectory, current_idx):
        """制御入力を計算（ゴール到達時の減速制約付き）"""
        # ノイズサンプリング
        epsilon = np.random.normal(0, self.sigma, (self.K, self.H, 3))
        
        # ゴールまでの距離
        goal_pos = target_trajectory[-1, :2]
        dist_to_goal = np.linalg.norm(x0[:2] - goal_pos)
        
        costs = np.zeros(self.K)
        
        for k in range(self.K):
            U_noisy = self.U + epsilon[k]
            U_noisy = np.clip(U_noisy, self.u_min, self.u_max)
            costs[k] = self.rollout(x0, U_noisy, target_trajectory, current_idx)
        
        # 重み計算
        min_cost = np.min(costs)
        exp_costs = np.exp(-(costs - min_cost) / self.lambda_)
        weights = exp_costs / np.sum(exp_costs)
        
        # 制御更新
        for t in range(self.H):
            weighted_noise = np.sum(weights[:, np.newaxis] * epsilon[:, t, :], axis=0)
            self.U[t] += weighted_noise
            self.U[t] = np.clip(self.U[t], self.u_min, self.u_max)
        
        u_opt = self.U[0].copy()
        
        # シフト
        self.U[:-1] = self.U[1:]
        self.U[-1] = 0
        
        return u_opt, min_cost

# ============================================================
# メイン実行
# ============================================================
print("\n" + "=" * 70)
print("ステップ1: A*経路計画")
print("=" * 70)

start_pos = np.array([0.5, 0.5])
goal_pos = np.array([9.0, 9.0])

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

# 経路点を間引き（計算効率化）
step = max(1, len(path_raw) // 30)
path_sampled = path_raw[::step]
if not np.allclose(path_sampled[-1], path_raw[-1]):
    path_sampled = np.vstack([path_sampled, path_raw[-1]])

print(f"サンプリング後: {len(path_sampled)}点")
print("最適化実行中...")

path_optimized = optimize_path(path_sampled, obstacles_rect)
print("経路最適化完了")

# 目標軌道の作成（状態ベクトル形式）
# [x, y, theta, vx_robot, vy_robot, omega]
# 注: vx_robot, vy_robotはロボット座標系での速度
target_trajectory = []
v_desired = 1.0  # 目標速度 [m/s] (高速化)

for i in range(len(path_optimized)):
    if i < len(path_optimized) - 1:
        # 次の点への方向を計算（グローバル座標系）
        dx = path_optimized[i+1, 0] - path_optimized[i, 0]
        dy = path_optimized[i+1, 1] - path_optimized[i, 1]
        theta_target = np.arctan2(dy, dx)
        
        # オムニホイールは任意の姿勢で移動可能だが、進行方向を向くと効率的
        # ロボット座標系での目標速度（前方に進む）
        vx_robot = v_desired
        vy_robot = 0.0
    else:
        # 最後の点では停止
        theta_target = target_trajectory[-1][2] if target_trajectory else 0
        vx_robot, vy_robot = 0, 0
    
    target_trajectory.append([path_optimized[i, 0], path_optimized[i, 1], 
                             theta_target, vx_robot, vy_robot, 0.0])

target_trajectory = np.array(target_trajectory)

# ============================================================
print("\n" + "=" * 70)
print("ステップ3: MPPI経路追従シミュレーション")
print("=" * 70)

# MPPIコントローラの初期化
mppi = OmniwheelMPPI(
    dynamics=omniwheel_dynamics,
    horizon=15,
    num_samples=100,
    lambda_param=1.0,
    sigma=np.array([0.8, 0.8, 0.3]),
    dt=0.1,
    obstacles_rect=obstacles_rect,
    inflated_map=inflated_map,
    cell_size=CELL_SIZE
)

# 初期状態
x_current = np.array([start_pos[0], start_pos[1], 0.0, 0.0, 0.0, 0.0])

# シミュレーション
x_history = [x_current.copy()]
u_history = []
cost_history = []

T_sim = 200
current_idx = 0

print("シミュレーション開始...")

for t in range(T_sim):
    # 目標軌道上のインデックスを管理（前進のみ）
    # 現在位置から一定範囲内で最も近い点を探す
    search_start = max(0, current_idx - 5)
    search_end = min(len(target_trajectory), current_idx + 20)
    if search_end > search_start:
        distances = np.linalg.norm(target_trajectory[search_start:search_end, :2] - x_current[:2], axis=1)
        current_idx = search_start + np.argmin(distances)
    
    # 終点に近づいたらインデックスを固定
    if current_idx >= len(target_trajectory) - 5:
        current_idx = len(target_trajectory) - 5
    
    # ゴール到達判定
    goal_dist = np.linalg.norm(x_current[:2] - goal_pos)
    if goal_dist < 0.3:
        print(f"ゴール到達! (t={t})")
        break
    
    # MPPI制御
    u_opt, cost = mppi.compute_control(x_current, target_trajectory, current_idx)
    
    # 状態更新
    x_current = omniwheel_dynamics(x_current, u_opt, mppi.dt)
    
    x_history.append(x_current.copy())
    u_history.append(u_opt)
    cost_history.append(cost)
    
    if t % 20 == 0:
        print(f"  t={t}: 位置=({x_current[0]:.2f}, {x_current[1]:.2f}), "
              f"ゴールまで={goal_dist:.2f}m")

x_history = np.array(x_history)
u_history = np.array(u_history)

print(f"\n最終位置: ({x_history[-1, 0]:.2f}, {x_history[-1, 1]:.2f})")
print(f"ゴール: ({goal_pos[0]:.2f}, {goal_pos[1]:.2f})")
print(f"誤差: {np.linalg.norm(x_history[-1, :2] - goal_pos):.3f}m")

# ============================================================
print("\n" + "=" * 70)
print("可視化")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(16, 14))

# --- グラフ1: 経路比較 ---
ax = axes[0, 0]

# 膨張マップを背景に表示
ax.imshow(inflated_map, origin='lower', extent=[0, MAP_SIZE, 0, MAP_SIZE],
         cmap='Reds', alpha=0.2, interpolation='nearest')

# 元の障害物
for ox, oy, w, h in obstacles_rect:
    rect = Rectangle((ox, oy), w, h, linewidth=1, 
                     edgecolor='black', facecolor='gray', alpha=0.7)
    ax.add_patch(rect)

# ロボットの大きさを示す円（スタート位置）
robot_circle = Circle((start_pos[0], start_pos[1]), ROBOT_RADIUS, 
                     edgecolor='green', facecolor='none', linewidth=2, 
                     linestyle='--', label=f'ロボット半径({ROBOT_RADIUS}m)')
ax.add_patch(robot_circle)

# 経路
ax.plot(path_raw[:, 0], path_raw[:, 1], 'c--', linewidth=1, alpha=0.5, label='A*生経路')
ax.plot(path_optimized[:, 0], path_optimized[:, 1], 'b-', linewidth=2, label='最適化経路')
ax.plot(x_history[:, 0], x_history[:, 1], 'r-', linewidth=2.5, label='実際の軌道')

# スタート・ゴール
ax.plot(start_pos[0], start_pos[1], 'go', markersize=15, label='スタート')
ax.plot(goal_pos[0], goal_pos[1], 'r*', markersize=20, label='ゴール')

ax.set_xlabel('X [m]')
ax.set_ylabel('Y [m]')
ax.set_title('4輪オムニホイール: 経路計画と追従')
ax.legend(loc='upper left')
ax.grid(True, alpha=0.3)
ax.axis('equal')
ax.set_xlim(-0.5, MAP_SIZE + 0.5)
ax.set_ylim(-0.5, MAP_SIZE + 0.5)

# --- グラフ2: 姿勢角の変化 ---
ax = axes[0, 1]
time = np.arange(len(x_history)) * mppi.dt
ax.plot(time, np.rad2deg(x_history[:, 2]), 'b-', linewidth=2)
ax.set_xlabel('時間 [s]')
ax.set_ylabel('姿勢角 [度]')
ax.set_title('ロボットの姿勢角')
ax.grid(True, alpha=0.3)

# --- グラフ3: 速度プロファイル ---
ax = axes[1, 0]
v_total = np.sqrt(x_history[:, 3]**2 + x_history[:, 4]**2)
ax.plot(time, v_total, 'g-', linewidth=2, label='速度')
ax.plot(time, np.abs(x_history[:, 5]), 'r-', linewidth=2, label='角速度')
ax.set_xlabel('時間 [s]')
ax.set_ylabel('速度 [m/s], 角速度 [rad/s]')
ax.set_title('速度プロファイル')
ax.legend()
ax.grid(True, alpha=0.3)

# --- グラフ4: 制御入力 ---
ax = axes[1, 1]
time_u = np.arange(len(u_history)) * mppi.dt
ax.plot(time_u, u_history[:, 0], 'r-', linewidth=2, label='ax')
ax.plot(time_u, u_history[:, 1], 'b-', linewidth=2, label='ay')
ax.plot(time_u, u_history[:, 2], 'g-', linewidth=2, label='alpha')
ax.set_xlabel('時間 [s]')
ax.set_ylabel('制御入力')
ax.set_title('制御入力 (ax, ay, alpha)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('05_omniwheel_mppi_output.png', dpi=150)
print("グラフを '05_omniwheel_mppi_output.png' に保存しました")
plt.close()

# ============================================================
# アニメーション作成
# ============================================================
print("\n" + "=" * 70)
print("アニメーション作成")
print("=" * 70)

fig_anim, ax_anim = plt.subplots(figsize=(10, 10))

def init_animation():
    ax_anim.clear()
    ax_anim.set_xlim(0, MAP_SIZE)
    ax_anim.set_ylim(0, MAP_SIZE)
    ax_anim.set_aspect('equal')
    ax_anim.grid(True, alpha=0.3)
    ax_anim.set_xlabel('X [m]', fontsize=12)
    ax_anim.set_ylabel('Y [m]', fontsize=12)
    return []

def animate(frame):
    ax_anim.clear()
    
    # 膨張マップを背景に表示
    ax_anim.imshow(inflated_map, origin='lower', extent=[0, MAP_SIZE, 0, MAP_SIZE],
                   cmap='Reds', alpha=0.2, interpolation='nearest')
    
    # 障害物
    for ox, oy, w, h in obstacles_rect:
        rect = Rectangle((ox, oy), w, h, linewidth=1, 
                         edgecolor='black', facecolor='gray', alpha=0.7)
        ax_anim.add_patch(rect)
    
    # 最適化経路
    ax_anim.plot(path_optimized[:, 0], path_optimized[:, 1], 'r-', 
                linewidth=2, alpha=0.5, label='最適化経路')
    
    # 現在までの軌跡
    ax_anim.plot(x_history[:frame+1, 0], x_history[:frame+1, 1], 'b-', 
                linewidth=2, label='実際の軌道')
    
    # スタートとゴール
    ax_anim.plot(start_pos[0], start_pos[1], 'go', markersize=12, 
                markerfacecolor='green', label='スタート')
    ax_anim.plot(goal_pos[0], goal_pos[1], 'r*', markersize=20, 
                markerfacecolor='red', label='ゴール')
    
    # 現在のロボット位置
    x_t = x_history[frame, 0]
    y_t = x_history[frame, 1]
    theta_t = x_history[frame, 2]
    
    # ロボットの円
    robot_circle = Circle((x_t, y_t), ROBOT_RADIUS, 
                          edgecolor='blue', facecolor='cyan', 
                          alpha=0.3, linewidth=2)
    ax_anim.add_patch(robot_circle)
    
    # ロボットの向き
    arrow_len = 0.3
    ax_anim.arrow(x_t, y_t, arrow_len*np.cos(theta_t), arrow_len*np.sin(theta_t),
                 head_width=0.15, head_length=0.1, fc='blue', ec='blue', linewidth=2)
    
    # 4輪オムニホイールの車輪表示
    wheel_offset = ROBOT_RADIUS * 0.7
    wheel_angles = [np.pi/4, 3*np.pi/4, -3*np.pi/4, -np.pi/4]  # FL, FR, RL, RR
    
    for i, angle in enumerate(wheel_angles):
        wx = x_t + wheel_offset * np.cos(theta_t + angle)
        wy = y_t + wheel_offset * np.sin(theta_t + angle)
        ax_anim.plot(wx, wy, 'ko', markersize=8, markerfacecolor='black')
    
    # 情報表示
    time_text = f't = {frame * mppi.dt:.1f}s'
    pos_text = f'位置: ({x_t:.2f}, {y_t:.2f})'
    theta_text = f'姿勢: {np.rad2deg(theta_t):.1f}°'
    goal_dist = np.linalg.norm(np.array([x_t, y_t]) - goal_pos)
    dist_text = f'ゴールまで: {goal_dist:.2f}m'
    
    info_text = f'{time_text}\n{pos_text}\n{theta_text}\n{dist_text}'
    ax_anim.text(0.5, 9.2, info_text, fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax_anim.set_xlim(0, MAP_SIZE)
    ax_anim.set_ylim(0, MAP_SIZE)
    ax_anim.set_aspect('equal')
    ax_anim.grid(True, alpha=0.3)
    ax_anim.set_xlabel('X [m]', fontsize=12)
    ax_anim.set_ylabel('Y [m]', fontsize=12)
    ax_anim.set_title('4輪オムニホイール MPPI制御', fontsize=14, fontweight='bold')
    ax_anim.legend(loc='upper left', fontsize=9)
    
    return []

# アニメーション作成（実時間と同期）
print("アニメーション作成中...")

# フレームレート設定（実時間と同期）
# mppi.dt = 0.1秒なので、10fps で実時間と同じ速度
# より滑らかにするため、フレーム補間なしで全フレーム使用
fps_realtime = 1.0 / mppi.dt  # 10 fps
playback_speed = 1.0  # 1.0=実時間, 2.0=2倍速, 0.5=スロー

fps = fps_realtime * playback_speed
interval_ms = 1000.0 / fps  # ミリ秒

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
    anim.save('05_omniwheel_mppi_animation.mp4', writer='ffmpeg', fps=int(fps), dpi=100)
    print(f"\nアニメーション保存完了: 05_omniwheel_mppi_animation.mp4")
    print(f"  動画時間 = シミュレーション時間 = {len(x_history) * mppi.dt:.1f}秒")
except Exception as e:
    print(f"MP4保存失敗 (ffmpegが必要): {e}")
    try:
        # GIFとして保存（低fps）
        anim.save('05_omniwheel_mppi_animation.gif', writer='pillow', fps=int(min(fps, 10)))
        print(f"\nアニメーション保存完了: 05_omniwheel_mppi_animation.gif")
    except Exception as e2:
        print(f"GIF保存も失敗: {e2}")

plt.close()

print("\n" + "=" * 70)
print("4輪オムニホイールの特徴:")
print("=" * 70)
print("✓ 全方向移動可能（ホロノミック）")
print("✓ その場回転可能")
print("✓ 横移動が自由")
print("✓ 複雑な経路の追従に適している")
print("\n✓ シミュレーション完了!")
