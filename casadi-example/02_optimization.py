"""
CasADi 数理最適化チュートリアル
非線形最適化、制約付き最適化の実例
"""
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt

# 日本語フォント設定
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Hiragino Sans', 'Yu Gothic', 'Meirio', 'Takao', 'IPAexGothic', 'IPAPGothic']
plt.rcParams['axes.unicode_minus'] = False  # マイナス記号の文字化け対策

print("=" * 60)
print("数理最適化チュートリアル")
print("=" * 60)

# ============================================================
# 例1: 制約なし最適化
# ============================================================
print("\n1. 制約なし最適化: Rosenbrock関数")
print("-" * 60)

# Rosenbrock関数: f(x,y) = (1-x)^2 + 100(y-x^2)^2
x = ca.SX.sym('x')
y = ca.SX.sym('y')
rosenbrock = (1 - x)**2 + 100 * (y - x**2)**2

# 最適化問題の設定
w = ca.vertcat(x, y)
nlp = {'x': w, 'f': rosenbrock}
opts = {'ipopt.print_level': 3, 'print_time': 1}
solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

# 複数の初期値から解く
initial_guesses = [[-1.5, 2.5], [0, 0], [2, 2]]
solutions = []

for i, x0 in enumerate(initial_guesses):
    print(f"\n初期値 {i+1}: x0 = {x0}")
    sol = solver(x0=x0)
    solutions.append(sol['x'])
    print(f"最適解: {sol['x'].T}")
    print(f"最適値: {sol['f']}")

# ============================================================
# 例2: 等式制約付き最適化
# ============================================================
print("\n" + "=" * 60)
print("2. 等式制約付き最適化")
print("-" * 60)

# 目的関数: minimize x^2 + y^2
# 制約条件: x + y = 1
x = ca.SX.sym('x')
y = ca.SX.sym('y')
obj = x**2 + y**2

# 等式制約
g_eq = x + y - 1

w = ca.vertcat(x, y)
nlp = {
    'x': w,
    'f': obj,
    'g': g_eq
}

opts = {'ipopt.print_level': 0, 'print_time': 0}
solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

# 等式制約: g = 0
sol = solver(x0=[0, 0], lbg=0, ubg=0)

print(f"目的関数: x^2 + y^2")
print(f"制約条件: x + y = 1")
print(f"最適解: x = {sol['x'][0]}, y = {sol['x'][1]}")
print(f"最適値: {sol['f']}")
print(f"制約確認: x + y = {float(sol['x'][0] + sol['x'][1])}")

# ============================================================
# 例3: 不等式制約付き最適化
# ============================================================
print("\n" + "=" * 60)
print("3. 不等式制約付き最適化")
print("-" * 60)

# 目的関数: minimize -(x*y)  (つまり maximize x*y)
# 制約条件: x + 2*y <= 3, x >= 0, y >= 0
x = ca.SX.sym('x')
y = ca.SX.sym('y')
obj = -(x * y)  # 最大化を最小化に変換

# 制約条件
g = ca.vertcat(x + 2*y)

# 変数の境界
w = ca.vertcat(x, y)
lbw = [0, 0]  # x >= 0, y >= 0
ubw = [ca.inf, ca.inf]

# 制約の境界
lbg = [-ca.inf]  # 下限なし
ubg = [3]        # x + 2*y <= 3

nlp = {
    'x': w,
    'f': obj,
    'g': g
}

opts = {'ipopt.print_level': 0, 'print_time': 0}
solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

sol = solver(x0=[1, 1], lbx=lbw, ubx=ubw, lbg=lbg, ubg=ubg)

print(f"目的関数: maximize x*y (または minimize -x*y)")
print(f"制約条件: x + 2*y <= 3, x >= 0, y >= 0")
print(f"最適解: x = {sol['x'][0]}, y = {sol['x'][1]}")
print(f"最大値: {-sol['f']}")  # 符号を戻す
print(f"制約確認: x + 2*y = {float(sol['x'][0] + 2*sol['x'][1])}")

# ============================================================
# 例4: 複雑な制約付き最適化 (円形領域内の最適化)
# ============================================================
print("\n" + "=" * 60)
print("4. 円形領域内の最適化")
print("-" * 60)

# 目的関数: minimize (x-3)^2 + (y-3)^2
# 制約条件: x^2 + y^2 <= 4 (半径2の円内)
x = ca.SX.sym('x')
y = ca.SX.sym('y')
obj = (x - 3)**2 + (y - 3)**2

# 制約: 円内
g = x**2 + y**2

w = ca.vertcat(x, y)
nlp = {
    'x': w,
    'f': obj,
    'g': g
}

opts = {'ipopt.print_level': 0, 'print_time': 0}
solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

sol = solver(x0=[0, 0], lbg=-ca.inf, ubg=4)

print(f"目的関数: (x-3)^2 + (y-3)^2")
print(f"制約条件: x^2 + y^2 <= 4 (半径2の円内)")
print(f"最適解: x = {sol['x'][0]}, y = {sol['x'][1]}")
print(f"最適値: {sol['f']}")
print(f"制約確認: x^2 + y^2 = {float(sol['x'][0]**2 + sol['x'][1]**2)}")

# ============================================================
# 可視化
# ============================================================
print("\n" + "=" * 60)
print("5. 可視化")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# --- グラフ1: Rosenbrock関数 ---
ax = axes[0, 0]
x_vals = np.linspace(-2, 2, 200)
y_vals = np.linspace(-1, 3, 200)
X, Y = np.meshgrid(x_vals, y_vals)
Z = (1 - X)**2 + 100 * (Y - X**2)**2

# 対数スケールで表示
contour = ax.contour(X, Y, np.log10(Z + 1), levels=20, cmap='viridis')
plt.colorbar(contour, ax=ax, label='log10(f+1)')

for i, x0 in enumerate(initial_guesses):
    ax.plot(x0[0], x0[1], 'o', markersize=8, label=f'初期値 {i+1}')
for i, sol_x in enumerate(solutions):
    ax.plot(float(sol_x[0]), float(sol_x[1]), '*', markersize=12, color='red')
    
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('Rosenbrock関数の最適化')
ax.legend()
ax.grid(True, alpha=0.3)

# --- グラフ2: 等式制約付き最適化 ---
ax = axes[0, 1]
x_vals = np.linspace(-1, 2, 100)
y_vals = np.linspace(-1, 2, 100)
X, Y = np.meshgrid(x_vals, y_vals)
Z = X**2 + Y**2

contour = ax.contour(X, Y, Z, levels=15, cmap='viridis')
plt.colorbar(contour, ax=ax)

# 制約線
x_line = np.linspace(-1, 2, 100)
y_line = 1 - x_line
ax.plot(x_line, y_line, 'r--', linewidth=2, label='制約: x+y=1')

# 最適解を保存
x_sol_eq = float(solver(x0=[0, 0], lbg=0, ubg=0)['x'][0])
y_sol_eq = float(solver(x0=[0, 0], lbg=0, ubg=0)['x'][1])
ax.plot(x_sol_eq, y_sol_eq, 'r*', markersize=15, label='最適解')

ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('等式制約付き最適化')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(-0.5, 1.5)
ax.set_ylim(-0.5, 1.5)

# --- グラフ3: 不等式制約付き最適化 ---
ax = axes[1, 0]
x_vals = np.linspace(0, 3.5, 100)
y_vals = np.linspace(0, 2, 100)
X, Y = np.meshgrid(x_vals, y_vals)
Z = X * Y  # maximize x*y

contour = ax.contourf(X, Y, Z, levels=15, cmap='viridis', alpha=0.7)
plt.colorbar(contour, ax=ax)

# 制約領域
x_constraint = np.linspace(0, 3, 100)
y_constraint = (3 - x_constraint) / 2
ax.fill_between(x_constraint, 0, y_constraint, alpha=0.3, color='gray', label='実行可能領域')
ax.plot(x_constraint, y_constraint, 'r--', linewidth=2, label='制約: x+2y=3')

# 最適解
nlp_ineq = {'x': ca.vertcat(x, y), 'f': -(x * y), 'g': ca.vertcat(x + 2*y)}
solver_ineq = ca.nlpsol('solver', 'ipopt', nlp_ineq, {'ipopt.print_level': 0, 'print_time': 0})
sol_ineq = solver_ineq(x0=[1, 1], lbx=[0, 0], ubx=[ca.inf, ca.inf], lbg=-ca.inf, ubg=3)
ax.plot(float(sol_ineq['x'][0]), float(sol_ineq['x'][1]), 'r*', markersize=15, label='最適解')

ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('不等式制約付き最適化 (maximize x*y)')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 3.5)
ax.set_ylim(0, 2)

# --- グラフ4: 円形領域内の最適化 ---
ax = axes[1, 1]
x_vals = np.linspace(-3, 5, 200)
y_vals = np.linspace(-3, 5, 200)
X, Y = np.meshgrid(x_vals, y_vals)
Z = (X - 3)**2 + (Y - 3)**2

contour = ax.contour(X, Y, Z, levels=20, cmap='viridis')
plt.colorbar(contour, ax=ax)

# 制約円
theta = np.linspace(0, 2*np.pi, 100)
x_circle = 2 * np.cos(theta)
y_circle = 2 * np.sin(theta)
ax.plot(x_circle, y_circle, 'r--', linewidth=2, label='制約: x²+y²=4')
ax.fill(x_circle, y_circle, alpha=0.2, color='gray', label='実行可能領域')

# 目標点
ax.plot(3, 3, 'gs', markersize=10, label='目標点 (3,3)')

# 最適解
nlp_circle = {'x': ca.vertcat(x, y), 'f': (x - 3)**2 + (y - 3)**2, 'g': x**2 + y**2}
solver_circle = ca.nlpsol('solver', 'ipopt', nlp_circle, {'ipopt.print_level': 0, 'print_time': 0})
sol_circle = solver_circle(x0=[0, 0], lbg=-ca.inf, ubg=4)
ax.plot(float(sol_circle['x'][0]), float(sol_circle['x'][1]), 'r*', markersize=15, label='最適解')

ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('円形領域内の最適化')
ax.legend()
ax.grid(True, alpha=0.3)
ax.axis('equal')
ax.set_xlim(-3, 5)
ax.set_ylim(-3, 5)

plt.tight_layout()
plt.savefig('02_optimization_output.png', dpi=150)
print("グラフを '02_optimization_output.png' に保存しました")
plt.show()

print("\n✓ 数理最適化チュートリアル完了!")
