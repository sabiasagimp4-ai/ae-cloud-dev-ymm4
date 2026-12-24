# Track 41: Sa_halftone（印刷式ハーフトーンスクリーン）

自作プラグイン **Sa_halftone**（After Effects C++、`Sabia_effects`
パック）の ae-cloud-dev（Rust）移植。ドット／ライン／クロス／
スクエアの網点スクリーンで画像を再現する点演算エフェクト。
各形状のサイズを必要インク面積 `a = 1 − value` から逆算する
ため、**スクリーンしたセルの平均＝元のトーン**になる（階調の
正確さが原典の主題）。Luminance モードは Ink／Paper の2色に
インクし、RGB モードはチャンネルごとにスクリーン角度を
30°ずつずらしてモアレを避ける。アルファは一切変えない。

原典は SDK 非依存の `Sa_halftoneMath.h`（184行）に純粋関数
として書かれ、階調再現を直接測る単体テスト `test/test_math.cpp`
が同梱されている。本移植のパリティ基準は調査ブリーフの決定
どおり **参照挙動＋原典テストの移植＋見た目**。preview ⇔ .aex
間のビット一致は、超越関数を ae_detmath に通すことで担保する。

## 仕様

| 項目 | 内容 |
|---|---|
| プラグイン | `tracks/41_halftone/crates/halftone_plugin`（cdylib） |
| プレビュー | `tracks/41_halftone/crates/halftone_preview`（ネイティブ CLI） |
| Match Name | `ONMK Sa_halftone` |
| カテゴリ | ONMK |
| 表示名 | Sa_halftone |
| スラッグ | `halftone` |
| パラメータ | 8（原典 UI の並び順そのまま） |
| 入力 | 描画領域のみ（SmartPreRender のマージン 0。halo 0 の点演算だが位置依存のため、原点付き SmartRender でレイヤー座標に固定） |
| 計算 | 行チャンク並列（ae_plugin_kit） |

## パイプライン（画素ごと、原典の内側ループそのまま）

1. 入力を premultiply し、原画（premultiplied）を保持する。
2. `sa_unpremul` の規則で straight に戻す: アルファ 1 は厳密に
   そのまま、アルファ ≤ 1e-6 は黒として読む、それ以外は割る。
3. スクリーン関数でインク無し率（1＝紙、0＝ベタインク）を返す:
   画素中心（レイヤー座標）を −Angle 回転して単位セルへ折り
   畳み、形状ごとの幾何で被覆率を計算する。
   - line: 半厚 `t = a/2` の帯（閉形式で面積正確）
   - square: 半辺 `s = √a/2` の正方形（同上）
   - cross: `t = (1 − √(1−a))/2` の十字（重なりを差し引いた
     閉形式）
   - dot: セル端で切り取られる円盤には閉形式の逆関数がない
     ため、半径を二分法（40回）で解いた65点テーブルを補間
4. Luminance モードは Rec.709 輝度を駆動し Ink→Paper を補間。
   RGB モードは各チャンネルを自前のスクリーン（角度 +0°/
   +30°/+60°）で処理し、Ink／Paper は使わない。
5. 再び premultiply し、Amount < 100% なら premultiplied 空間
   で原画へ線形にクロスフェードする。アルファは入力のまま。

## 再現した原典の癖・規約

- **階調再現が本体**: ドットの半径テーブルは「切り取られた
  円盤の面積」の逆関数。素朴な `r = √(a/π)` では暗部で
  約3.6%（8bit で約9 LSB）平均がずれ、テストで検出できる
  ことを負例テストで固定している。
- **スクリーンはレイヤー座標に固定**: 原作どおりサンプル
  位置は `層座標 + 0.5`。部分描画（タイル）は kit の
  `smart_render_region_at` で原点を受け取り、全体描画の
  切り出しとビット一致する。
- **Cell Size／Edge Softness はダウンスケール倍率で拡縮**:
  原作の PreRender と同じく両軸平均の係数を掛けるため、
  半解像度プレビューでもスクリーンの裁ち方が変わらない。
- **Edge Softness 0 はハードエッジ**: 原作で意図的に床を
  外した仕様（クリスプなビットマップ印刷の見た目）。
  smoothstep の幅 0 は割り算せずハードな段差になる。
- **半透明の色は unpremultiply して読む**: 50% アルファの
  白は輝度 1 として紙側に載る。premultiplied のまま読むと
  柔らかいマットの縁が沈む、という原典の設計判断そのまま。
- **未知の Shape は Dot**: 原作の switch の default アーム
  どおり。未知の Channel は Luminance 扱い（原作は
  `== RGB` のときだけ RGB 経路）。

## 精度についての注記（原典との差異）

原典は f32（`cosf`／`acosf`／`sqrtf`）で計算する。本移植は
スクリーン幾何を f64 で計算し、超越関数を ae_detmath
（sin/cos、`acos` は `atan2(√(1−x²), x)`、sqrt は IEEE 正確）
に通す。これは preview（Linux）と .aex（Windows）のビット
一致をプラットフォーム非依存に保つための選択で、原典との
差は最終 ulp 級の塵としてクロスチェックで実測している
（下記）。パラメータ・テーブル構造・判定規則は原典どおり。

## 計算量

画素あたり定数時間（回転＋折り畳み＋形状ごとの smoothstep
最大2回）。半径テーブル（65点×二分法40回）はフレームに
1回だけ。全面が一様に速い部類。

## 検証

```sh
cargo test --release --locked -p halftone_preview   # 単体・性質テスト
scripts/cloud/build.sh halftone                      # Sa_halftone.aex をビルド
python3 scripts/cloud/parity.py halftone             # preview ⇔ .aex ビット一致
scripts/cloud/check.sh dist/Sa_halftone.aex --depths 8,16,32
```

単体テストの内訳: 既定値・ラベルの一致、サニタイズ、原典
`test/test_math.cpp` 全10節の移植（切り取り円盤の面積、
半径ソルバの往復、両極端の平坦さ、出力 [0,1]、**セル平均＝
元のトーン（全形状で誤差 2% 未満）**、トーンに対する単調性、
セルの周期性、回転の相殺、クランプとハードエッジ、決定性）、
素朴な半径が階調テストに落ちることの負例、Amount 0 の恒等性、
平坦トーンの端点一致、アルファ不変と完全透明の零出力、
半透明白が紙側に載ること、RGB モードのチャンネル別角度、
描画平均の階調追従、ワーカー数不変性（1/2/3/8）、
部分描画 = 全体描画、原点付き部分描画 = 全体描画の切り出し、
HDR・NaN の有限性。

実測（2026-11-26）: プレビューテスト **26 件合格**（effect.rs 23 +
preview 3）。C++ 原典の独立転写（NumPy float32 オラクル、
`local/xcheck/halftone_ref.py`）とのクロスチェックは
8ケース中7ケースで **最大 1 LSB・平均 0.0007 LSB 以下**。
残る1ケース（Line＋ソフトネス 0 のハードエッジ）では
769,860 画素中 **1 画素だけ 255 LSB** の差があったが、その
画素は境界から 3.9e-07 の位置にあり、f32 転写側の最終 ulp で
反転したものと特定した（正確な f64 計算では Rust 側の判定が
正しい）。パリティは 11 ケース × 2 画像 = **22/22 ビット一致**
（max 0、ハードエッジのケースを含む）。`check.sh`（深度
8/16/32）は **15/15 合格**。実行時間はネイティブプレビューで
1170×656 デフォルト約 15〜22 ms、aexlo 経由 1920×1080 で
約 0.3〜0.6 秒（ホスト込み）。

## パラメータ

| # | 名前 | 型 | 範囲（valid / スライダ） | 既定値 |
|---|---|---|---|---|
| 1 | Shape | popup | Dot / Line / Cross / Square | Dot |
| 2 | Cell Size | float px | 1..1000 / 1..40 | 8.0 |
| 3 | Screen Angle | angle | — | 45° |
| 4 | Edge Softness | float px | 0..50 / 0..4 | 1.0 |
| 5 | Channel | popup | Luminance / RGB | Luminance |
| 6 | Ink Color | color | — | 黒 (0, 0, 0) |
| 7 | Paper Color | color | — | 白 (255, 255, 255) |
| 8 | Amount | float % | 0..100 / 0..100 | 100 |

## 制限

- After Effects 実機での動作は未検証（aexlo 経由のパリティと
  チェックで代替）。
- 原作の表示名・登録名（`Sa_halftone 2`／`Sabiasagi
  Sa_halftone2`、恒久サフィックス）は付けない。ブリーフの
  決定どおり Rust 版は ONMK 命名（マッチ名 `ONMK Sa_halftone`、
  表示名 `Sa_halftone`）に統一し、原作 .aex とは別エフェクト
  として共存する（原作プリセットとの互換はない）。
- パリティ TOML に非デフォルトの Ink／Paper 色のケースは
  含めていない（aexlo に色パラメータの確立した綴りがない
  ため。sikiiti と同じ扱いで、プレビューテストとクロス
  チェックでカバー）。
