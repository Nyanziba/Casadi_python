"""
CasADi 基礎チュートリアル
シンボリック変数、関数、微分の基本
"""
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt

# 日本語フォント設定
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Hiragino Sans', 'Yu Gothic', 'Meirio', 'Takao', 'IPAexGothic', 'IPAPGothic']
plt.rcParams['axes.unicode_minus'] = False  # マイナス記号の文字化け対策

print("=" * 60)
print("1. シンボリック変数の作成")
print("=" * 60)

# スカラー変数
x = ca.SX.sym('x')
y = ca.SX.sym('y')
print(f"シンボリック変数 x: {x}")
print(f"シンボリック変数 y: {y}")

# ベクトル変数
x_vec = ca.SX.sym('x_vec', 3)
print(f"\n3次元ベクトル変数: {x_vec}")

# 行列変数
X_mat = ca.SX.sym('X_mat', 2, 2)
print(f"\n2x2行列変数:\n{X_mat}")

print("\n" + "=" * 60)
print("2. シンボリック式の作成")
print("=" * 60)

# 数式の定義
expr1 = x**2 + y**2
expr2 = ca.sin(x) * ca.cos(y)
expr3 = ca.exp(-(x**2 + y**2))

print(f"式1: x^2 + y^2 = {expr1}")
print(f"式2: sin(x)*cos(y) = {expr2}")
print(f"式3: exp(-(x^2 + y^2)) = {expr3}")

print("\n" + "=" * 60)
print("3. 関数の定義と評価")
print("=" * 60)

# CasADi関数の作成
f = ca.Function('f', [x, y], [expr1], ['x', 'y'], ['f'])
print(f"関数定義: {f}")

# 関数の評価
result = f(3, 4)
print(f"\nf(3, 4) = {result}")
print(f"実際の計算: 3^2 + 4^2 = {3**2 + 4**2}")

print("\n" + "=" * 60)
print("4. 微分の計算")
print("=" * 60)

# 1階微分
df_dx = ca.jacobian(expr1, x)
df_dy = ca.jacobian(expr1, y)
print(f"∂f/∂x (x^2 + y^2) = {df_dx}")
print(f"∂f/∂y (x^2 + y^2) = {df_dy}")

# ヘッセ行列
hessian = ca.hessian(expr1, ca.vertcat(x, y))[0]
print(f"\nヘッセ行列:\n{hessian}")

# 微分関数の作成
# ca.Function(name, inputs, outputs) でCasADi関数を作成
# - 第1引数 'grad_f': 関数の名前（デバッグ用）
# - 第2引数 [x, y]: 入力変数のリスト（この関数が受け取る引数）
# - 第3引数 [ca.jacobian(...).T]: 出力のリスト
#   * ca.jacobian(expr1, ca.vertcat(x, y)): expr1の勾配を計算（1×2の行ベクトル）
#   * .T: 転置して2×1の列ベクトルにする（数学的な勾配ベクトルの表記に合わせる）
#   * ca.vertcat(x, y): xとyを縦に結合して[x; y]の列ベクトルを作成
grad_f = ca.Function('grad_f', [x, y], [ca.jacobian(expr1, ca.vertcat(x, y)).T])
print(f"\n勾配関数: {grad_f}")
print(f"勾配 at (2, 3): {grad_f(2, 3)}")
print(f"  (数学的には ∇f = [∂f/∂x; ∂f/∂y] = [2x; 2y] = [4; 6])")

print("\n" + "=" * 60)
print("5. 簡単な最適化問題")
print("=" * 60)

# 最小化問題: minimize (x-1)^2 + (y-2)^2
x_opt = ca.SX.sym('x')
y_opt = ca.SX.sym('y')
obj = (x_opt - 1)**2 + (y_opt - 2)**2

# 最適化変数をベクトルにまとめる
w = ca.vertcat(x_opt, y_opt)

# NLPソルバーの設定
# ca.nlpsol(name, solver_type, nlp_dict, options) で非線形最適化ソルバーを作成
# - 第1引数 'solver': ソルバーの識別名
# - 第2引数 'ipopt': 使用するソルバー（IPOPT = Interior Point Optimizer）
# - 第3引数 nlp: 最適化問題の定義
#   * 'x': 最適化変数（決定変数）
#   * 'f': 目的関数（最小化したい関数）
#   * 'g': 制約関数（オプション、ここでは制約なし）
# - 第4引数 opts: ソルバーのオプション設定
#   * 'ipopt.print_level': 0（ログ出力なし）、3（標準）、5（詳細）
#   * 'print_time': 0（計算時間非表示）、1（表示）
nlp = {'x': w, 'f': obj}
opts = {'ipopt.print_level': 0, 'print_time': 0}
solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

# 初期値から解く
# solver(x0=初期値, lbx=下限, ubx=上限, lbg=制約下限, ubg=制約上限)
sol = solver(x0=[0, 0])
x_solution = sol['x']

print(f"目的関数: (x-1)^2 + (y-2)^2")
print(f"最適解: x = {x_solution[0]}, y = {x_solution[1]}")
print(f"最小値: {sol['f']}")

print("\n" + "=" * 60)
print("6. 可視化")
print("=" * 60)

# 関数のプロット
x_vals = np.linspace(-3, 3, 100)
y_vals = np.linspace(-3, 3, 100)
X, Y = np.meshgrid(x_vals, y_vals)

# CasADi関数を使って評価
Z = np.zeros_like(X)
for i in range(len(x_vals)):
    for j in range(len(y_vals)):
        Z[j, i] = float(f(X[j, i], Y[j, i]))

plt.figure(figsize=(12, 5))

# 等高線図
plt.subplot(1, 2, 1)
contour = plt.contour(X, Y, Z, levels=20)
plt.colorbar(contour)
plt.plot(float(x_solution[0]), float(x_solution[1]), 'r*', markersize=15, label='最適解')
plt.xlabel('x')
plt.ylabel('y')
plt.title('f(x,y) = x² + y² の等高線')
plt.legend()
plt.grid(True)

# 3Dプロット
ax = plt.subplot(1, 2, 2, projection='3d')
ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
ax.scatter([float(x_solution[0])], [float(x_solution[1])], [float(sol['f'])], 
           color='red', s=100, label='最適解')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('f(x,y)')
ax.set_title('f(x,y) = x² + y² の3D表示')

plt.tight_layout()
plt.savefig('01_basics_output.png', dpi=150)
print("グラフを '01_basics_output.png' に保存しました")
plt.show()

print("\n✓ 基礎チュートリアル完了!")
