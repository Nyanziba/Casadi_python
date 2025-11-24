# CasADi チュートリアルプロジェクト

CasADiを使った数理最適化、MPC（モデル予測制御）、MPPI（Model Predictive Path Integral）のハンズオン教材です。

## 📚 内容

このプロジェクトには以下のチュートリアルプログラムが含まれています：

### 1. 基礎 (`01_basics.py`)
- シンボリック変数の作成
- 関数定義と評価
- 微分計算（ヤコビアン、ヘッセ行列）
- 簡単な最適化問題

### 2. 数理最適化 (`02_optimization.py`)
- Rosenbrock関数の最適化
- 等式制約付き最適化
- 不等式制約付き最適化
- 円形領域内の最適化

### 3. MPC - モデル予測制御 (`03_mpc.py`)
- 線形システムのMPC（台車の位置制御）
- 非線形システムのMPC（カートポール/倒立振子）
- リアルタイムシミュレーション

### 4. MPPI - Model Predictive Path Integral (`04_mppi.py`)
- サンプリングベース制御
- 2D目標到達問題
- 障害物回避

## 🚀 セットアップ

### 必要な環境
- Python 3.8以上
- CasADi
- NumPy
- Matplotlib

### インストール方法

#### Pixiを使用（推奨）
```bash
cd casadi-example
pixi install
pixi shell
```

#### pipを使用
```bash
pip install casadi numpy matplotlib
```

## 📖 使い方

### チュートリアルの実行

各プログラムを順番に実行してください：

```bash
# 1. 基礎
python 01_basics.py

# 2. 数理最適化
python 02_optimization.py

# 3. MPC
python 03_mpc.py

# 4. MPPI
python 04_mppi.py
```

### ハンズオン資料

詳細な理論解説とコード例は `TUTORIAL.md` を参照してください：

```bash
# マークダウンビューアーで開く
code TUTORIAL.md  # VS Code
# または
open TUTORIAL.md  # macOS
```

## 📊 出力

各プログラムは実行結果を画像として保存します：

- `01_basics_output.png` - 基礎的な関数の可視化
- `02_optimization_output.png` - 最適化問題の結果
- `03_mpc_output.png` - MPC制御のシミュレーション
- `04_mppi_output.png` - MPPI制御の軌道

## 🎯 学習の流れ

1. **基礎編** (30分)
   - CasADiの基本操作
   - シンボリック計算
   - 自動微分

2. **最適化編** (45分)
   - 制約なし最適化
   - 制約付き最適化
   - 実用例

3. **MPC編** (60分)
   - モデル予測制御の理論
   - 線形MPC
   - 非線形MPC

4. **MPPI編** (60分)
   - サンプリングベース制御
   - MPCとの比較
   - 障害物回避

## 🔧 カスタマイズ

### パラメータの調整

各プログラムでは以下のパラメータを調整できます：

#### MPC (`03_mpc.py`)
```python
dt = 0.1      # サンプリング時間
N = 20        # 予測ホライゾン
Q = ca.DM.eye(2) * [10, 1]  # 状態コスト重み
R = 0.1       # 制御入力コスト重み
```

#### MPPI (`04_mppi.py`)
```python
horizon = 20         # 予測ホライゾン
num_samples = 100    # サンプル数
lambda_param = 1.0   # 温度パラメータ
sigma = 0.5          # 探索ノイズ
```

## 📚 参考資料

### 公式ドキュメント
- [CasADi公式サイト](https://web.casadi.org/)
- [CasADi User Guide](https://web.casadi.org/docs/)

### 関連書籍
- "Model Predictive Control: Theory, Computation, and Design" - Rawlings et al.
- "Predictive Control for Linear and Hybrid Systems" - Borrelli et al.

## 🤝 コントリビューション

バグ報告や改善提案は大歓迎です！

## 📝 ライセンス

MIT License

## ✨ 特徴

- ✅ 実行可能なコード例
- ✅ 詳細なコメント（日本語）
- ✅ 可視化付き
- ✅ 段階的な学習カリキュラム
- ✅ 実用的な応用例

## 🎓 対象者

- ロボティクスエンジニア
- 制御工学の学生
- 最適化に興味がある方
- MPCを実装したい方

---

Happy Learning! 🚀
