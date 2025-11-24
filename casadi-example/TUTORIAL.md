# CasADi ハンズオン: 数理最適化とモデル予測制御

## 目次
1. [はじめに](#はじめに)
2. [CasADi基礎](#casadi基礎)
3. [数理最適化](#数理最適化)
4. [モデル予測制御 (MPC)](#モデル予測制御-mpc)
5. [Model Predictive Path Integral (MPPI)](#model-predictive-path-integral-mppi)
6. [実践演習](#実践演習)

---

## はじめに

### CasADiとは

**CasADi (Computer Algebra System with Automatic Differentiation)** は、数値最適化のためのオープンソースツールです。

**主な特徴:**
- ✅ シンボリック数式処理
- ✅ 自動微分 (Automatic Differentiation)
- ✅ 非線形最適化ソルバー (IPOPT, SQP等)との統合
- ✅ Python, MATLAB, C++から利用可能
- ✅ 高速な計算性能

**用途:**
- ロボティクス制御
- 軌道最適化
- モデル予測制御 (MPC)
- プロセス最適化
- 機械学習

### 環境セットアップ

```bash
# Pixiを使用した環境構築
pixi init casadi-example
cd casadi-example
pixi add python casadi numpy matplotlib ipopt

# または pip を使用
pip install casadi numpy matplotlib
```

---

## CasADi基礎

### 1. シンボリック変数

CasADiでは、`SX`（スカラー式）と`MX`（行列式）の2種類のシンボリック型があります。

```python
import casadi as ca

# スカラー変数
x = ca.SX.sym('x')
y = ca.SX.sym('y')

# ベクトル変数
v = ca.SX.sym('v', 3)  # 3次元ベクトル

# 行列変数
M = ca.SX.sym('M', 2, 2)  # 2x2行列
```

**SX vs MX:**
- **SX**: より高速、式が小さい場合に適している
- **MX**: より汎用的、大規模問題に適している

### 2. 数式の定義

```python
# 基本的な演算
expr = x**2 + 2*x*y + y**2

# 三角関数
trig_expr = ca.sin(x) * ca.cos(y)

# 指数・対数
exp_expr = ca.exp(x) + ca.log(y)

# 条件式
cond_expr = ca.if_else(x > 0, x, -x)  # 絶対値
```

### 3. 関数の作成と評価

```python
# CasADi関数の定義
f = ca.Function('f', [x, y], [expr], ['x', 'y'], ['output'])

# 関数の評価
result = f(3, 4)  # 3^2 + 2*3*4 + 4^2 = 49
print(result)
```

#### `ca.Function`の引数詳細

`ca.Function(name, inputs, outputs, [input_names], [output_names])` の構造：

**必須引数:**
- **第1引数 `name`** (文字列): 関数の名前
  - デバッグ時のエラーメッセージやログに表示される
  - 例: `'my_function'`, `'grad_f'`

- **第2引数 `inputs`** (リスト): 入力変数のリスト
  - この関数が受け取る引数（シンボリック変数）
  - 例: `[x]`, `[x, y]`, `[x, y, z]`

- **第3引数 `outputs`** (リスト): 出力のリスト
  - この関数が返す値（シンボリック式）
  - 例: `[expr]`, `[result1, result2]`

**オプション引数:**
- **第4引数 `input_names`** (リスト): 入力の名前（省略可）
- **第5引数 `output_names`** (リスト): 出力の名前（省略可）

**例:**
```python
# 勾配関数の作成
grad_f = ca.Function('grad_f', [x, y], [ca.jacobian(expr, ca.vertcat(x, y)).T])

# 呼び出し方
result = grad_f(2, 3)  # 点(2,3)での勾配を計算
```

**ポイント:**
- `ca.jacobian(expr, ca.vertcat(x, y))`: $\nabla f = [\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}]$ （1×2の行ベクトル）
- `.T`: 転置して2×1の列ベクトル $\begin{bmatrix}\frac{\partial f}{\partial x} \\ \frac{\partial f}{\partial y}\end{bmatrix}$ にする
- `ca.vertcat(x, y)`: xとyを縦に結合して $\begin{bmatrix}x \\ y\end{bmatrix}$ の列ベクトルを作成

### 4. 微分の計算

CasADiの最大の強みは**自動微分**です。

```python
# 1階微分 (ヤコビアン)
J = ca.jacobian(expr, ca.vertcat(x, y))
print(f"勾配: {J}")

# 2階微分 (ヘッセ行列)
H = ca.hessian(expr, ca.vertcat(x, y))[0]
print(f"ヘッセ行列: {H}")

# 微分関数の作成
grad_f = ca.Function('grad_f', [x, y], [J.T])
result_grad = grad_f(2, 3)
```

**自動微分の利点:**
- 数値微分より高精度
- 手動微分より簡単
- 計算効率が良い

### 5. 実装例: 基礎

実行: `python 01_basics.py`

このプログラムでは以下を学びます：
- シンボリック変数の作成
- 関数定義と評価
- 微分計算
- 簡単な最適化問題

---

### 数理最適化

### NLPソルバーの設定

CasADiで最適化問題を解くには、`ca.nlpsol`関数を使用します。

```python
# NLP問題の定義
nlp = {'x': w, 'f': obj}

# ソルバー設定
opts = {'ipopt.print_level': 0, 'print_time': 0}

# ソルバーの作成
solver = ca.nlpsol('solver', 'ipopt', nlp, opts)
```

#### `ca.nlpsol`の引数詳細

`ca.nlpsol(name, solver_name, nlp_dict, options)` の構造：

**必須引数:**
- **第1引数 `name`** (文字列): ソルバーの名前
  - 識別用の名前（任意の文字列）
  - 例: `'solver'`, `'my_optimizer'`

- **第2引数 `solver_name`** (文字列): 使用するソルバーの種類
  - `'ipopt'`: Interior Point Optimizer（最も一般的、非線形最適化に強い）
  - `'sqpmethod'`: Sequential Quadratic Programming
  - `'qpoases'`: Quadratic Programming（二次計画問題用）
  - など

- **第3引数 `nlp_dict`** (辞書): 最適化問題の定義
  - `'x'`: 最適化変数（決定変数）
  - `'f'`: 目的関数（最小化したい関数）
  - `'g'`: 制約関数（等式・不等式制約、省略可）
  - `'p'`: パラメータ（省略可）

- **第4引数 `options`** (辞書): ソルバーのオプション
  - `'ipopt.print_level'`: ログの出力レベル（0=出力なし、3=詳細、5=最詳細）
  - `'print_time'`: 計算時間の表示（0=非表示、1=表示）
  - `'ipopt.tol'`: 収束判定の許容誤差（デフォルト: 1e-8）
  - `'ipopt.max_iter'`: 最大反復回数（デフォルト: 3000）

**例:**
```python
# 最適化問題: minimize (x-1)^2 + (y-2)^2
x_opt = ca.SX.sym('x')
y_opt = ca.SX.sym('y')
obj = (x_opt - 1)**2 + (y_opt - 2)**2
w = ca.vertcat(x_opt, y_opt)

# NLP定義
nlp = {
    'x': w,      # 最適化変数
    'f': obj     # 目的関数
}

# ソルバー作成
opts = {'ipopt.print_level': 0, 'print_time': 0}
solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

# 実行
sol = solver(x0=[0, 0])  # x0: 初期値
print(f"最適解: {sol['x']}")
print(f"最適値: {sol['f']}")
```

**ソルバーの実行:**
```python
sol = solver(
    x0=[0, 0],      # 初期値（必須）
    lbx=-ca.inf,    # 変数の下限（省略可）
    ubx=ca.inf,     # 変数の上限（省略可）
    lbg=0,          # 制約の下限（省略可）
    ubg=0           # 制約の上限（省略可）
)
```

**戻り値:**
- `sol['x']`: 最適解（変数の値）
- `sol['f']`: 最適値（目的関数の値）
- `sol['g']`: 制約の値
- `sol['lam_x']`: 変数の境界制約に対するラグランジュ乗数
- `sol['lam_g']`: 制約に対するラグランジュ乗数

### 最適化問題の一般形

$$
\begin{align}
\min_{x} \quad & f(x) \\
\text{s.t.} \quad & g(x) = 0 \quad \text{(等式制約)} \\
& h(x) \leq 0 \quad \text{(不等式制約)} \\
& x_{\min} \leq x \leq x_{\max} \quad \text{(境界制約)}
\end{align}
$$

### CasADiでの最適化

```python
import casadi as ca

# 最適化変数
x = ca.SX.sym('x')
y = ca.SX.sym('y')

# 目的関数
obj = (x - 1)**2 + (y - 2)**2

# 制約条件
g = x + y - 3  # 等式制約: x + y = 3

# NLP問題の定義
w = ca.vertcat(x, y)
nlp = {
    'x': w,           # 最適化変数
    'f': obj,         # 目的関数
    'g': g            # 制約
}

# ソルバー設定
opts = {
    'ipopt.print_level': 3,
    'ipopt.tol': 1e-8
}
solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

# 最適化実行
sol = solver(
    x0=[0, 0],      # 初期値
    lbg=0, ubg=0    # 等式制約: g = 0
)

print(f"最適解: {sol['x']}")
print(f"最適値: {sol['f']}")
```

### 最適化問題の種類

#### 1. 制約なし最適化

$$\min_{x} f(x)$$

例: Rosenbrock関数

$$f(x, y) = (1-x)^2 + 100(y-x^2)^2$$

#### 2. 等式制約付き最適化

$$
\begin{align}
\min_{x, y} \quad & x^2 + y^2 \\
\text{s.t.} \quad & x + y = 1
\end{align}
$$

解法: ラグランジュ乗数法

#### 3. 不等式制約付き最適化

$$
\begin{align}
\min_{x, y} \quad & -(xy) \\
\text{s.t.} \quad & x + 2y \leq 3 \\
& x, y \geq 0
\end{align}
$$

解法: KKT条件（Karush-Kuhn-Tucker）

### 実装例: 数理最適化

実行: `python 02_optimization.py`

このプログラムでは以下を学びます：
- Rosenbrock関数の最適化
- 等式制約付き最適化
- 不等式制約付き最適化
- 円形領域内の最適化

---

## モデル予測制御 (MPC)

### MPCの基本概念

**MPC (Model Predictive Control)** は、システムのモデルを用いて未来の状態を予測し、最適な制御入力を計算する手法です。

#### MPCの動作原理

```
現在状態 x[k]
    ↓
予測ホライゾン内で最適化
    ├─ ステップ k+1
    ├─ ステップ k+2
    ├─ ...
    └─ ステップ k+N
    ↓
最適制御系列 u*[k], u*[k+1], ..., u*[k+N-1]
    ↓
最初の制御 u*[k] を適用
    ↓
次のステップで繰り返し (Receding Horizon)
```

### MPC最適化問題

$$
\begin{align}
\min_{U} \quad & \sum_{k=0}^{N-1} \left[ (x_k - x_{ref})^T Q (x_k - x_{ref}) + u_k^T R u_k \right] \\
& + (x_N - x_{ref})^T Q_f (x_N - x_{ref}) \\
\text{s.t.} \quad & x_{k+1} = f(x_k, u_k) \quad \forall k \in [0, N-1] \\
& x_0 = x_{current} \\
& u_{\min} \leq u_k \leq u_{\max}
\end{align}
$$

**パラメータ:**
- $N$: 予測ホライゾン
- $Q$: 状態コスト重み行列
- $R$: 制御入力コスト重み行列
- $Q_f$: 終端コスト重み行列
- $x_{ref}$: 目標状態

### 線形MPCの実装

```python
import casadi as ca

# システムパラメータ
dt = 0.1
N = 20  # 予測ホライゾン

# 状態空間モデル: x[k+1] = A*x[k] + B*u[k]
A = ca.DM([[1, dt], [0, 1]])
B = ca.DM([[0], [dt]])

# 最適化問題
opti = ca.Opti()

# 決定変数
X = opti.variable(2, N+1)  # 状態軌道
U = opti.variable(1, N)    # 制御入力系列

# パラメータ
X0 = opti.parameter(2, 1)
X_ref = opti.parameter(2, 1)

# コスト関数
Q = ca.DM.eye(2) * ca.DM([10, 1])
R = ca.DM.eye(1) * 0.1

cost = 0
for k in range(N):
    state_error = X[:, k] - X_ref
    cost += state_error.T @ Q @ state_error
    cost += U[:, k].T @ R @ U[:, k]

opti.minimize(cost)

# 動力学制約
for k in range(N):
    opti.subject_to(X[:, k+1] == A @ X[:, k] + B @ U[:, k])

# 初期状態制約
opti.subject_to(X[:, 0] == X0)

# 制御入力制約
u_max = 2.0
for k in range(N):
    opti.subject_to(opti.bounded(-u_max, U[:, k], u_max))

# ソルバー
opti.solver('ipopt')

# 実行
opti.set_value(X0, [0, 0])
opti.set_value(X_ref, [5, 0])
sol = opti.solve()
```

### 非線形MPC

非線形システムの場合：

$$x_{k+1} = f(x_k, u_k)$$

例: カートポール（倒立振子）

$$
\begin{align}
\ddot{\theta} &= \frac{g \sin\theta - \cos\theta \cdot \frac{u + m L \dot{\theta}^2 \sin\theta}{M+m}}{L(\frac{4}{3} - \frac{m \cos^2\theta}{M+m})} \\
\ddot{x} &= \frac{u + m L \dot{\theta}^2 \sin\theta - m L \ddot{\theta} \cos\theta}{M+m}
\end{align}
$$

### 実装例: MPC

実行: `python 03_mpc.py`

このプログラムでは以下を学びます：
- 線形システムのMPC（台車の位置制御）
- 非線形システムのMPC（カートポール）
- 制約の扱い方
- リアルタイムMPCのシミュレーション

---

## Model Predictive Path Integral (MPPI)

### MPPIの基本概念

**MPPI** は、確率的サンプリングに基づく制御手法です。MPCと異なり、勾配計算が不要で非線形性の強いシステムに適用できます。

### MPPIアルゴリズム

1. **ノイズサンプリング**: 制御入力にランダムノイズを加える
   $$\tilde{u}_k^{(i)} = u_k + \epsilon_k^{(i)}, \quad \epsilon_k^{(i)} \sim \mathcal{N}(0, \Sigma)$$

2. **軌道ロールアウト**: 各サンプルで未来軌道を計算
   $$x_{k+1}^{(i)} = f(x_k^{(i)}, \tilde{u}_k^{(i)})$$

3. **コスト計算**: 各軌道のコストを評価
   $$S^{(i)} = \sum_{k=0}^{H-1} c(x_k^{(i)}, u_k^{(i)})$$

4. **重み計算**: ソフトマックスで重みを計算
   $$w^{(i)} = \frac{\exp(-\frac{1}{\lambda} S^{(i)})}{\sum_{j=1}^{K} \exp(-\frac{1}{\lambda} S^{(j)})}$$

5. **制御更新**: 重み付き平均で制御を更新
   $$u_k \leftarrow u_k + \sum_{i=1}^{K} w^{(i)} \epsilon_k^{(i)}$$

### MPPIのパラメータ

- **$K$**: サンプル数（多いほど精度向上、計算時間増加）
- **$H$**: 予測ホライゾン
- **$\lambda$**: 温度パラメータ（小さいほど最良サンプルに集中）
- **$\Sigma$**: ノイズの共分散行列（探索の大きさ）

### MPPIの実装

```python
import numpy as np

class MPPI:
    def __init__(self, dynamics, cost_func, horizon, num_samples, 
                 lambda_param, sigma, u_dim, u_min, u_max):
        self.f = dynamics
        self.cost = cost_func
        self.H = horizon
        self.K = num_samples
        self.lambda_ = lambda_param
        self.sigma = sigma
        self.u_dim = u_dim
        self.u_min = u_min
        self.u_max = u_max
        self.U = np.zeros((self.H, self.u_dim))
    
    def compute_control(self, x0):
        # ノイズサンプリング
        epsilon = np.random.normal(0, self.sigma, 
                                   (self.K, self.H, self.u_dim))
        
        costs = np.zeros(self.K)
        
        # 各サンプルのコスト計算
        for k in range(self.K):
            U_noisy = np.clip(self.U + epsilon[k], 
                            self.u_min, self.u_max)
            costs[k] = self.rollout(x0, U_noisy)
        
        # 重み計算
        min_cost = np.min(costs)
        exp_costs = np.exp(-(costs - min_cost) / self.lambda_)
        weights = exp_costs / np.sum(exp_costs)
        
        # 制御更新
        for t in range(self.H):
            weighted_noise = np.sum(
                weights[:, np.newaxis] * epsilon[:, t, :], axis=0
            )
            self.U[t] += weighted_noise
            self.U[t] = np.clip(self.U[t], self.u_min, self.u_max)
        
        u_opt = self.U[0].copy()
        self.U[:-1] = self.U[1:]  # シフト
        self.U[-1] = 0
        
        return u_opt
```

### MPC vs MPPI

| 特徴 | MPC | MPPI |
|------|-----|------|
| **計算方法** | 勾配ベース最適化 | サンプリングベース |
| **必要な情報** | システムの微分可能性 | 状態遷移関数のみ |
| **適用範囲** | 滑らかなシステム | 非滑らかなシステムも可 |
| **計算コスト** | 中程度 | 高い（サンプル数に依存） |
| **並列化** | 困難 | 容易 |
| **ロバスト性** | 局所最適解に陥りやすい | 確率的探索で広範囲探索 |

### 実装例: MPPI

実行: `python 04_mppi.py`

このプログラムでは以下を学びます：
- MPPIアルゴリズムの実装
- 2D目標到達問題
- 障害物回避問題
- MPCとの比較

---

## 実践演習

### 演習1: 山登りロボット

**問題:** ロボットが山を登る最適な経路を求める

$$
\begin{align}
\min_{u} \quad & \int_0^T (u^2 + 10 \cdot h(x)) dt \\
\text{s.t.} \quad & \dot{x} = v \\
& \dot{v} = u - g \sin(\alpha(x)) \\
& |u| \leq u_{max}
\end{align}
$$

ここで $h(x)$ は高さ、$\alpha(x)$ は傾斜角度。

### 演習2: ドローンの軌道計画

**問題:** 3次元空間でのドローンの軌道最適化

状態: $[x, y, z, v_x, v_y, v_z]$
制御: $[F_x, F_y, F_z]$ （推力）

制約:
- 最大推力制限
- 障害物回避
- 速度制限

### 演習3: 車両の駐車問題

**問題:** 非ホロノミック制約を持つ車両の駐車

$$
\begin{align}
\dot{x} &= v \cos\theta \\
\dot{y} &= v \sin\theta \\
\dot{\theta} &= v \tan\phi / L
\end{align}
$$

状態: $[x, y, \theta]$（位置と方向）
制御: $[v, \phi]$（速度とステアリング角）

---

## まとめ

### CasADiの利点

✅ **強力な自動微分機能**
- ヤコビアン、ヘッセ行列の自動計算
- 計算グラフの最適化

✅ **豊富なソルバー連携**
- IPOPT (Interior Point Optimizer)
- QPOASES (Quadratic Programming)
- SNOPT, WORHP など

✅ **高速な計算性能**
- C++バックエンド
- コード生成機能

✅ **柔軟な問題定義**
- 非線形最適化
- 動的最適化
- パラメータ推定

### 制御手法の選択指針

| 状況 | 推奨手法 |
|------|----------|
| 線形システム、高速計算 | 線形MPC |
| 非線形だが滑らか | 非線形MPC |
| 非滑らか、不連続 | MPPI |
| 確率的環境 | MPPI |
| 高精度制御 | MPC |
| ロバスト性重視 | MPPI |

### 次のステップ

1. **実システムへの適用**
   - ROSとの統合
   - リアルタイム実装
   - ハードウェア制約の考慮

2. **高度な手法**
   - Tube MPC (ロバストMPC)
   - Stochastic MPC
   - Learning-based MPC

3. **最適化の深化**
   - 混合整数計画 (MINLP)
   - 多目的最適化
   - 分散最適化

---

## 参考資料

### 公式ドキュメント
- [CasADi公式サイト](https://web.casadi.org/)
- [CasADi User Guide](https://web.casadi.org/docs/)

### 書籍
- Borrelli, F., et al. "Predictive Control for Linear and Hybrid Systems"
- Rawlings, J. B., et al. "Model Predictive Control: Theory, Computation, and Design"

### 論文
- Williams, G., et al. "Model Predictive Path Integral Control using Covariance Variable Importance Sampling" (2015)
- Andersson, J., et al. "CasADi: A software framework for nonlinear optimization and optimal control" (2019)

---

## お問い合わせ

質問やフィードバックは以下まで：
- GitHub Issues
- メール: [your-email@example.com]

**Happy Optimizing! 🚀**
