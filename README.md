# `umcc-kit`

凍結したローカル LLM（重みを更新しないベースモデル）に対して、**独立して学習した外部センサー用プロジェクタ（カメラ・音響・1D 振動など）を後付けし、事前監査と協調推論を行うためのツールキット**および研究論文リポジトリです。

- **研究論文（全文）**: [paper/UMCC_Paper.md](./paper/UMCC_Paper.md)
- **監査スコアカード実測例**: [results/audit_report.md](./results/audit_report.md)
- **3センサー協調推論ログ**: [results/sensorbus_demo_output.json](./results/sensorbus_demo_output.json)

---

## 背景と解決する課題

オンプレミスやエッジ環境でローカル LLM に複数センサー（カメラ映像・環境音・振動波形など）を接続する場合、実運用では次の3つの課題が生じます。

1. **共同学習のコスト**: 既存のマルチモーダルモデルは視覚・音声を事前に共同学習した固定構成であり、現場固有のセンサー（振動計・熱画像・独自計測器など）を追加するたびにモデル全体を再学習するのは現実的ではない。
2. **プロジェクタ装着時の干渉**: 外部モダリティ用の軽量プロジェクタ（センサー特徴量を LLM の表現空間へ写像する小さなネットワーク）を独立学習して装着すると、元のテキスト読解能力が低下したり、入力変化に追従せず事前知識で回答してしまう問題が起きる。
3. **複数センサー間の競合**: 共同学習していない複数プロジェクタを同時に接続すると、互いの特徴表現が干渉し、クロスモーダルな統合推論が破綻しやすい。

`umcc-kit` は、**ベース LLM を完全に凍結したまま、センサーごとに独立した Layer-0 プロジェクタ（数 MB〜十数 MB）を学習・監査・協調運用する**ための一連のコンポーネントを提供します。

---

## 収録コンポーネント

### 1. `mmproj-audit`（[umcc_kit/audit.py](./umcc_kit/audit.py)）— プロジェクタ事前監査ツール
学習済みプロジェクタ（`.umcc` 形式）を本番環境へ組み込む前に、以下の4軸で自動評価し `GO / CONDITIONAL / NO-GO` を判定します。

- **Standalone Accuracy**: 対象モダリティ単体での認識精度。
- **Forward Interference**: 無関係なセンサー入力を前置した際の、ベース LLM のテキスト読解精度の維持率。テキスト質問に対してセンサー側の語彙を出力してしまう **Modality Override（モダリティ上書き）** の発生率も併せて計測します。
- **Reverse Interference**: 無関係なテキスト文脈が混在した際の、センサー認識精度の維持率。
- **Counterfactual Swap（反事実スワップ整合率）**: センサー入力の属性・配置・状態を反転させたペアの両方で正しく回答が切り替わる割合。事前分布への過剰依存を検出します。

### 2. `UMCC SensorBus`（[umcc_kit/sensorbus.py](./umcc_kit/sensorbus.py)）— 自律 Materialization 協調ランタイム
共同学習していない複数の独立プロジェクタを、単一の凍結 LLM 上で協調させる推論ランタイムです。以下の3段階で処理を行います。

1. **Capability-Contract プランニング**: 各プラグインはマニフェスト（`manifest.json`）に対応可能なプローブ質問の契約リストを宣言します。凍結 LLM はユーザ質問と SOP（標準作業手順書）から、必要なモダリティとプローブのみを自律的に JSON で選択します。
2. **分離 Materialization（自然言語への明示展開）**: 選択された各センサーを**1つずつ単独で**推論して観測事実を自然言語へ変換します。複数プロジェクタを同時に通さないことで、センサー間のクロス干渉を構造的に回避します。
3. **Exact-Key 保護と最終統合**: 機器 UUID や型番などの厳密識別子（Exact-Key）を正規表現で検出し、プロジェクタを外したネイティブの凍結 LLM が「展開済み観測事実＋SOP＋厳密識別子」を統合して最終回答を生成します。

---

## エンドツーエンド検証結果

完全凍結の `Qwen/Qwen2.5-7B-Instruct`（BF16・単一 GPU）上での検証結果です。

### 1. `mmproj-audit` 監査結果（[results/audit_report.md](./results/audit_report.md)）

| Plugin | Modality | Injection | Standalone | Forward Int (維持率) | Override 率 | Reverse Int | Counterfactual Swap | **判定** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vision_clip_k4_layer0` | vision | `layer0` | 100.0% | **100.0%** (100.0%) | 0.0% | 82.5% | 100.0% | **GO** |
| `vision_clip_k4_kv` | vision | `kv` | 80.0% | **0.0%** (0.0%) | **80.0%** | 72.5% | 50.0% | **NO-GO** |
| `vibration_1d_k4_layer0` | vibration | `layer0` | 100.0% | **100.0%** (100.0%) | 0.0% | 27.5% | 100.0% | **GO** |

- `vision_clip_k4_kv`（全層 KV 直接注入）では、テキスト質問に対して視覚語彙（`triangle`, `red circle` 等）を出力する Modality Override（80.0%）を自動検出し `NO-GO` と判定。
- 約2分で独立学習した 1D 振動センサー `vibration_1d_k4_layer0` は、Standalone・Forward Int・Counterfactual Swap すべて 100.0% で `GO` 判定（同時に Reverse Int 27.5% を検出し、Materialization による分離運用を推奨）。

### 2. `UMCC SensorBus` 3センサー協調診断デモ（[results/sensorbus_demo_output.json](./results/sensorbus_demo_output.json)）

共同学習を一切行っていない3つの独立プラグイン（`vision` + `audio` + `vibration`）を装着し、工場タービン（`TURB-4092`, UUID: `f47ac10b-58cc-4372-a567-0e02b2c3d479`）の保守 SOP と照合させた結果：

- **自律プランニング**: SOP の条件から右側ランプ（Indicator Lamp B）・音響・振動のみが必要と判断し、不要な左側ランプへのプローブを自律的に省略。
- **処理時間**: 3センサーの分離 Materialization は合計 **175〜190 ms**（プランニング・最終統合を含む全体は約 4.3 秒）。
- **シナリオ A（`bearing wear` + `alarm` + 右ランプ `blue`）**: 機器 UUID を正確に引用した **Level-1 Emergency Shutdown** と Lamp B（`blue`）の報告を出力。
- **シナリオ B（`rotor imbalance` + `bell` + 右ランプ `yellow`）**: 機器 UUID を正確に引用した **Routine Balancing** と Lamp B（`yellow`）の報告へ正確に切り替え。

---

## クイックスタート

```bash
git clone https://github.com/unco3/umcc-kit.git
cd umcc-kit
pip install -r requirements.txt
pip install -e .

# 独立3センサー学習 → mmproj-audit → 自律 Materialization 3センサー診断を一括実行
python examples/run_demo.py
```

---

## ディレクトリ構成

```text
umcc-kit/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── paper/
│   └── UMCC_Paper.md              # UMCC 統合研究論文（Part I + Part II）
├── umcc_kit/
│   ├── __init__.py
│   ├── projectors.py              # Layer-0 / Cached-BOS KV プロジェクタ実装と .umcc PluginSpec
│   ├── audit.py                   # mmproj-audit 監査エンジンと Markdown レポート生成
│   ├── sensorbus.py               # UMCCSensorBus ランタイム・Exact-Key 保護・1D 振動学習器
│   └── synthetic.py               # 自己完結型の視覚・音響・テキスト合成ベンチマーク
├── examples/
│   └── run_demo.py                # エンドツーエンド実行デモ
└── results/
    ├── audit_report.md            # 実測監査レポート
    └── sensorbus_demo_output.json # 実測 3センサー自律診断ログ
```

## ライセンス

[MIT License](./LICENSE)
