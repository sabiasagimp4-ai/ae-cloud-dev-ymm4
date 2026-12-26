# Track 34 — DisplaceEdge

輪郭を液体ガラスのように屈折させる「蜃気楼エッジ」変位。自作プラグイン
Sa_displacedge（YMM4、C# + HLSL）の Rust 移植。OKLab L の Scharr エッジ
フィールドをぼかして流れ場を作り、エッジ法線と発散なしカールノイズの渦で
画素を押し流す。変位したサンプルはスペクトル分散スイープ（S_DistortChroma
式のプリズムフリンジ）で拾い直し、虹色のグリントが輪郭の稜線に乗る。
平坦部と弱い輪郭は動かない。

## 仕様

| 項目 | 内容 |
|---|---|
| 表示名 / カテゴリ | DisplaceEdge / ONMK |
| マッチ名 | `ONMK DisplaceEdge` |
| 入力 | レイヤー全体（SmartFX、全体マージン） |
| ビット深度 | 8 / 16 / 32 bpc |
| アルファ | Composite は中心画素のアルファをそのまま返す。デバッグ表示（Flow Direction / Strength Mask）は元のシェーダと同様にアルファ 1 を書く |

## パラメータ（YMM4 版の UI 順、全 20 個）

| # | 名前 | 型 | 範囲 | 既定値 |
|---|---|---|---|---|
| 1 | Detection Scale | float | 0–32（0 でエッジ検出なし） | 1.5 |
| 2 | Threshold | int | 0–255 | 40 |
| 3 | Contrast | float | 0.01–16 | 1 |
| 4 | Radius | float | 0–512 | 48 |
| 5 | Strength | float | 0–2000（スライダー 0–400） | 46 |
| 6 | Turbulence | % | 0–100 | 60 |
| 7 | Turbulence Detail | int | 1–8 | 4 |
| 8 | Swirl Size | float | 8–4000 | 220 |
| 9 | Flow Speed | % | 0–10000（スライダー 0–1000） | 100 |
| 10 | Dispersion | % | 0–3200（スライダー 0–800） | 35 |
| 11 | Dispersion Steps | int | 3–128 | 16 |
| 12 | Warp Red | % | −800–800 | 50 |
| 13 | Warp Blue | % | −800–800 | 100 |
| 14 | Warp Rotation | float | −180–180 | 0 |
| 15 | Iridescence | % | 0–100 | 55 |
| 16 | Light Angle | float | −180–180 | 55 |
| 17 | Seed | int | −4096–4096 | 0 |
| 18 | Phase | int | −10000–10000 | 0 |
| 19 | Output | popup | Composite / Flow Direction / Strength Mask | Composite |
| 20 | Sampling Quality | popup | Standard / Fast | Standard |

## パイプライン

1. **エッジフィールド** — プリマルチプライ済み入力をバイリニアサンプルし、
   タップごとに unpremultiply → saturate → sRGB デコード → OKLab L を評価して
   Scharr（÷16、中心タップ省略）。`(gx·a, gy·a, mag·a, a)` と中心アルファで
   パックする。
2. **ぼかし** — パック済みフィールドに 3 回ボックスブラー（`r = round(Radius/√3)`、
   縦→横、端は複製、除数は固定）。ぼけたアルファで割ると α 重み付き平均に戻る。
   マスクは `clamp01((mag − Threshold/255×0.12)/0.05)` に `pow(mask, 1/Contrast)`。
3. **流れ** — エッジ法線（`gradient × (mag > 1e-5 ? 1/mag : 0)`）と、回転オクターブ
   値ノイズ fBm の解析勾配から作るカールノイズ `curl = (g.y, −g.x)` を
   Turbulence でブレンドし、正規化（長さ ≤ 1e-5 はゼロ）。変位は
   `flow × Strength × mask`。
4. **スペクトルスイープ** — 変位先を中心に、法線を Warp Rotation で回した方向へ
   `Dispersion × signed_warp`（赤端 Warp Red / 青端 Warp Blue）だけずらした位置を
   テーブル（ガウス σ0.35、中心 0.85/0.5/0.15、チャンネル毎に正規化）の重みで合成。
   Fast は質量と一次モーメントを保ったまま最大 8 タップへ凝縮。サンプルは
   プリマルチプライ、境界は反射（S_DistortChroma と同じ）。
5. **グリント** — `ndotl^8 × mask × Iridescence` を IQ コサインパレット
   （位相 = `mag×10 + animTime×0.05 + curl.x×0.6`）で加算し、最後に saturate。

## 時間の扱い（AE 化に伴う設計判断）

- 元の C# ホストはフレーム番号を `time` として渡し、
  `animTime = frame × FlowSpeed + Phase` でアニメーションする。本移植も
  フレーム番号ベース（`current_time / time_step` を切り捨て、リポジトリ共通の
  ルール）で、壁時計は使わない。同じフレームは常に同じ画素を返す。
- レート定数はシェーダ側（渦ドリフト 0.015 / グリント位相 0.05）を採用。
  Python プレビューの `--time` は「秒」で、レートも 0.35 / 1.3 と別体系 —
  本にしなかった（基準は製品版 HLSL）。
- Phase はフレーム等価単位で、Phase=3 @ frame 0 は frame 3 @ Phase=0 と一致する
  （プロパティテストで固定）。

## 再現した原作の癖

- Composite で「Dispersion ≤ 1e-5 または Strength ≤ 0」かつ「Iridescence ≤ 1e-5」
  のときは C# 側のグラフバイパスと同じく入力そのまま（恒等）。
- カールを使わない画素でも、Turbulence が効くブレンドはシェーダの初期値
  `curlDir = (1, 0)` をそのまま受ける。
- 縮退ベクトルのガードはシェーダ式（重み・長さの閾値 1e-5）。Python 参照の
  `max(1e-6, len)` 式（縮退時に方向を捏造しうる）は採らない。
- 既定値（Radius 48）はフルサイズのフレーム向け。小さい画像では、ぼけた
  勾配量がカットオフ未満に薄まってマスクが全面 0 になることがある
  （参照実装でも同じ。小画像向けのテストは Radius を下げて行う）。
- ノイズハッシュ `frac(sin(dot) × 43758.5453)` は sin の最終ビットに敏感。
  f32 の引数は参照とビット一致するが、sin 自体は実装間で 1 ulp 程度揺れる
  （原作の GPU/CPU 間の差と同じ性質）。

## 移植方針メモ

- 真値の優先順位は製品版 HLSL ＞ Python 参照。フィールドのぼかしだけは
  調査ブリーフの方針で参照側（3 回ボックス）を採用し、製品版の D2D
  ガウスブラーと差し替えた。
- エッジフィールドの部品は Track 32 AoHue と近縁だが、ぼかしの端の扱いが
  違う（AoHue は有効重みで正規化、こちらは端複製＋固定除数）ため、
  AoHue の前例どおりキットへは切り出さずトラック内に置いた。
- 超越関数はすべて `ae_detmath` 経由（プレビューと .aex のビット一致のため）。

## 検証

- プレビューのテスト 26 件パス（恒等ケース、フレーム決定性
  ＝同じフレームでビット一致・frame+1 で変化・Flow Speed 0 で凍結・
  Phase とフレームの等価性、ワーカー数不変、部分レンダー＝全体の切り抜き、
  アルファ保持、HDR/NaN の有限性、fBm 解析勾配と有限差分の一致、
  カールの発散ゼロ、スペクトルテーブルの質量・一次モーメント保存）。
- Python 参照（製品版ルールへ書き起こしたオラクル）との照合
  （合成画像 320×200、Radius 16）: ノイズなし経路
  （Turbulence 0 / Iridescence 0）で最大 1 LSB（PNG 量子化のみ）、
  既定値では平均 0.05 LSB・99.2% の画素が 1 LSB 以内、アルファは完全一致。
  残差はハッシュの sin 最終ビット差が硬いエッジで増幅されたもの。
- パリティ: .aex（aexlo/Wine）とネイティブプレビューが 10 ケース × 2 画像
  すべてでビット一致（max 0）。
- check.sh: パターン＋テスト画像 4 枚を 8/16/32 bpc で 15/15 パス。
- 実行時間: 既定値で 1170×656 を約 3 秒（ネイティブプレビュー、無負荷時）。

## YMM4 版

`crates/displaceedge_ffi/`（C ABI cdylib）+ `ymm4/`（薄い C# プラグイン）で
YMM4 でも動く（Track 16 Spectral で確立した方式。詳細は
`ymm4/README.md` と `crates/displaceedge_ffi/README.md`）。

パラメーターは AE 順の f64 スロットで渡す。色・ポイントのパラメーターは
無いので展開はなく、AE パラメーター 20 個に対してスロット 20 個、加えて
末尾にフレーム番号の追加スロット 1 つ（全 21 スロット）：

| スロット | 名前 | 単位 | 既定値 |
| --- | --- | --- | --- |
| 0 | Detection Scale | 画素（有効 0〜32） | 1.5 |
| 1 | Threshold | 0〜255（整数スライダー） | 40 |
| 2 | Contrast | 有効 0.01〜16 | 1 |
| 3 | Radius | 画素（有効 0〜512） | 48 |
| 4 | Strength | 画素（有効 0〜2000、スライダー 0〜400） | 46 |
| 5 | Turbulence | %（有効 0〜100、コアは割合で保持） | 60.00000238418579 |
| 6 | Turbulence Detail | 回（有効 1〜8、整数スライダー） | 4 |
| 7 | Swirl Size | 画素（有効 8〜4000） | 220 |
| 8 | Flow Speed | %（有効 0〜10000、スライダー 0〜1000、コアは倍率で保持） | 100 |
| 9 | Dispersion | %（有効 0〜3200、スライダー 0〜800、コアは割合で保持） | 34.99999940395355 |
| 10 | Dispersion Steps | タップ（有効 3〜128、整数スライダー） | 16 |
| 11 | Warp Red | %（有効 −800〜800、コアは割合で保持） | 50 |
| 12 | Warp Blue | %（有効 −800〜800、コアは割合で保持） | 100 |
| 13 | Warp Rotation | 度（有効 −180〜180） | 0 |
| 14 | Iridescence | %（有効 0〜100、コアは割合で保持） | 55.000001192092896 |
| 15 | Light Angle | 度（有効 −180〜180） | 55 |
| 16 | Seed | 有効 −4096〜4096（整数スライダー） | 0 |
| 17 | Phase | 有効 −10000〜10000（整数スライダー） | 0 |
| 18 | Output | 1=Composite / 2=Flow Direction / 3=Strength Mask | 1 |
| 19 | Sampling Quality | 1=Standard / 2=Fast | 1 |
| 20 | Frame（追加スロット） | フレーム番号 | 0 |

検証（この VM で実施）：

- FFI テスト **29/29 通過**（うち FFI 固有 6 件、コアのテスト 23 件を
  取り込み）：パリティフィクスチャ（test01・test02、パリティ TOML の
  全 10 ケース＝default / steps3 / fast_quality / flow_mode / mask_mode /
  no_turbulence_no_glint / identity / phase_seed / big_warp_rotation /
  fine_detail、いずれもフレーム 0）で ABI 出力が `effect::render` と
  ビット一致（原寸、タイト＋パディング付きストライド）。BGRA8 は
  恒等パラメーター集合（Dispersion 0 + Iridescence 0）でバイト往復が
  完全一致、float 経路とも一致。α=1/2 の premultiplied 往復も
  ビット一致（比較対象はコア出力の premultiplied 化）。フレーム
  スロットが animTime を駆動すること（フレーム 0/30 がコアの
  各フレームのレンダーと一致、Flow Speed 0 ではフレームが無力）も
  確認。既定値補完（NULL・短い配列・余分な値）とエラーコード 4 種も確認。
- `cargo xwin build -p displaceedge_ffi` で `displaceedge_ffi.dll` を生成
  （警告なし、エクスポート 3 関数を確認）。
- C# は YMM4Lite 4.57.0.1 に対して **警告 0 / エラー 0** でビルドでき、
  `user\plugin\DisplaceEdgeYmm4\` に `DisplaceEdgeYmm4.dll` と
  `displaceedge_ffi.dll` を配置済み。
- **YMM4 本体での表示・動作確認は未実施**（実機の Windows で要確認、
  リポジトリ全トラック共通）。特にポップアップの表示名、整数
  スライダーの端数の切り捨て、フレーム番号でアニメーションが進む
  こと、アイテムがフレーム全体でない場合の母集団の違いは実機で
  初確認になる。
- AE 版との差：エッジ場の母集団は YMM4 ではアイテムのフレームに
  なる（AE はレイヤー全体）。同じ画素同士なら出力はビット一致する。
  全ての距離は AE でも `ds` で拡縮されないため倍率の差は無い。
  % 系の既定 3 つ（Turbulence / Dispersion / Iridescence）は AE の
  登録式で f32 割合を広げた値を運ぶ（Track 67 の f32 広げ）が、
  境界変換でコアの既定値に正確に戻る。コアはサンプリングを全て
  内部 premultiplied から行いタップごとに α ガードで戻すため、
  隠れた色は AE 版でも寄与せず、premultiplied 経由で失うものはない。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、Intel Xeon 2.3 GHz（Linux の仮想マシン）の 4 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。出力は全パターンで旧版とバイト単位で同じ（BGRA8 と RGBA32F の計 7 入力で確認）。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 565.14 | 115.76 | 63.51 | **8.90×** |
| Output=FlowDirection | 373.47 | 153.24 | 45.21 | **8.26×** |
| Output=StrengthMask | 303.55 | 81.97 | 43.20 | **7.03×** |
| Quality=Fast | 487.83 | 102.21 | 57.78 | **8.44×** |
| DetectionScale=0 | 675.00 | 60.94 | 23.29 | **28.98×** |
| DetectionScale=8 | 619.38 | 100.47 | 49.23 | **12.58×** |
| Threshold=0 | 737.31 | 139.50 | 76.46 | **9.64×** |
| Threshold=200 | 446.17 | 101.96 | 54.41 | **8.20×** |
| Contrast=0.5 | 567.30 | 119.89 | 67.39 | **8.42×** |
| Contrast=4 | 572.39 | 122.09 | 67.08 | **8.53×** |
| Radius=0 | 518.24 | 111.60 | 61.69 | **8.40×** |
| Radius=8 | 555.85 | 117.99 | 63.09 | **8.81×** |
| Radius=200 | 612.85 | 124.61 | 67.07 | **9.14×** |
| Strength=0 | 412.79 | 93.63 | 49.47 | **8.34×** |
| Strength=200 | 562.24 | 121.56 | 68.71 | **8.18×** |
| Turbulence=0 | 553.03 | 114.84 | 63.48 | **8.71×** |
| Turbulence=100 | 553.34 | 115.80 | 63.62 | **8.70×** |
| TurbDetail=1 | 517.84 | 115.98 | 62.11 | **8.34×** |
| TurbDetail=8 | 649.75 | 161.59 | 77.00 | **8.44×** |
| Dispersion=0 | 404.49 | 93.56 | 49.37 | **8.19×** |
| Dispersion=200 | 561.83 | 117.80 | 64.44 | **8.72×** |
| DispersionSteps=3 | 445.54 | 99.79 | 55.15 | **8.08×** |
| DispersionSteps=64 | 1025.05 | 184.37 | 96.45 | **10.63×** |
| Iridescence=0 | 541.17 | 113.93 | 61.45 | **8.81×** |
| Iridescence=100 | 565.33 | 116.76 | 63.51 | **8.90×** |
| Frame=30 | 558.78 | 115.61 | 63.62 | **8.78×** |
<!-- speed:end -->
