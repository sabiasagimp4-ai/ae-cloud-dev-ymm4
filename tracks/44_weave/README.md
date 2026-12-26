# Track 44: Sa_weave（バスケット織り）

画像を横と縦の帯に切り、交差ごとに上下を市松状に交互させて織り込んだ
ように見せるエフェクト。各帯は円筒状に陰影付けされ、帯の方向に沿って
符号交互のずれ（スタッガ）が入るため、単なる格子模様ではなく編まれた
布の質感になる。帯の縁は Gap 分だけ沈んで影になる。元の Sabia_effects /
Sa_Plugins パックの Sa_weave（`Sa_weaveMath.h` + `Sa_weave.cpp`）の移植。

## 仕様

| 項目 | 値 |
| --- | --- |
| 表示名 | `Sa_weave` |
| カテゴリ | `ONMK` |
| マッチ名 | `ONMK Sa_weave` |
| パラメータ | 5（原典の UI 順そのまま） |
| 入力 | 1（追加レイヤー・複数時刻とも不要） |
| チェックアウト拡大 | 描画マージン = ceil(Strip Width) + 1（上下左右） |

## パイプライン（画素ごと、原典の内側ループそのまま）

1. 帯の割当：`i = floor(px / pitch)`、`j = floor(py / pitch)`。
   交差 (i, j) で上になる帯は `(i + j) & 1 == 0` なら横帯、それ以外は縦帯。
2. 陰影は「見えている帯」の幅内位置 `f`（横帯なら y 方向、縦帯なら x 方向の
   小数部）から決まる：`t = (clamp01(f) − 0.5) * 2`、
   `round = sqrt(1 − clamp01(t²))`（円筒プロファイル）、
   `shade = clamp01(lerp(1 − Depth, 1, round))`。
   Gap > 0 のとき、帯の縁までの距離 `min(f, 1 − f)` に
   `smoothstep(0, Gap, edge)` を掛け、縁は 0 へ落ちる。
3. サンプリング位置：見えている帯は**自身の方向に沿ってのみ**ずれる。
   横帯 j は `sx = px + ((j & 1) ? +1 : −1) * shift`（`shift = Strip Offset × pitch`）、
   縦帯 i は `sy = py + ((i & 1) ? +1 : −1) * shift`。垂直方向には決して変位しない。
4. エッジクランプ付き bilinear で premultiplied サンプルし、rgb にだけ
   shade を掛ける（alpha はサンプルしたまま）。
5. Amount < 1 のとき、入力画素（premultiplied）と全チャンネルを lerp。

## 再現した原典の癖・規約

- **帯は自分の方向にしか滑らない**：横帯が y に動くと交差ごとに織りが
  裂けるため、原典の test [5] が固定している仕様の核。両軸にずらす
  「改良」はしない。
- **符号交互のスタッガ**：隣り合う帯は逆方向に滑る（test [6]）。
  これがないと「絵の上に格子を描いただけ」になる。
- **原点をまたいで織りは続く**：`floor` を使うため負座標でも帯は
  継続し、原点で鏡像にならない（test [8]）。`& 1` の偶奇は負の
  インデックスでも C++（2の補数）と一致させる。
- **サンプルは edge-clamp**：帯は固いリボンなので、端の外は透明では
  なく縁の画素が伸びる。穴が空くと「裂け」に見えるため。
- **陰影は色だけ**：premultiplied の rgb のみに掛かり、alpha は
  サンプルした値のまま。半透明な帯は透明さを保つ。
- **織り格子は絶対座標に固定**：region 描画でもフル描画の切り取りと
  一致する（kit の absolute-coordinate region 描画を使用）。
- Strip Width はダウンスンプル係数（x/y 平均）でスケールする（原典どおり）。

## 精度についての注記（原典との差異）

ジオメトリは f64 で計算する（このリポジトリの移植規約）。使う超越関数は
sqrt のみで、これは IEEE 正確なので ae_detmath への経由は不要。
原典（float32）との差は last-ulp のノイズに限る：float32 の bilinear
重みと f64 の重みの丸め差が、8bit 換算で最大 1 LSB に現れる画素が
写真素材で散発する程度（下記クロスチェック）。

命名の差異：原典の再構築版は表示名 `Sa_weave 2`／マッチ名
`Sabiasagi Sa_weave2`（恒久サフィックス「2」）だが、この移植は
バッチ2の命名規約に従い表示名 `Sa_weave`／マッチ名 `ONMK Sa_weave`
とする。また原典の `sa_weave_init` は pitch を下限 2 で止めるだけで
上限は掛けないが、本移植は settings() で AE の有効範囲 [2, 300] に
クランプする（他の移植トラックと同じ扱い）。shift の割合は原典どおり
init ではクランプしない（パラメータ範囲 0–100% が bound する）。

## 計算量

画素ごとに定数時間（bilinear サンプル1回＋sqrt 1回）。並列は行バンド分割で、worker 数に依存しない。

## 検証

- プレビューテスト **23/23 通過**（`cargo test --release --locked -p weave_preview`）：
  原典 `test_math.cpp` の全9節を移植（市松の交互、円筒陰影、帯は自分の
  方向にしか滑らない、隣接帯の逆方向スタッガ、周期性、負座標、決定性
  ほか）、設定の sanitize、Amount 0 = 入力一致、ゼロ強度 = 入力一致、
  帯方向サンプリングの厳密値、帯中心は無陰影・縁は shade どおりに暗い、
  alpha は shade されない、worker invariance（1/2/3/8）、
  region = フル描画の切り取り、layer origin 付き region、HDR/NaN の有限性。
- パリティ **26/26 bit-identical**（`scripts/cloud/parity.py weave`、
  13ケース × test01/test02 1920×1080、結果
  `local/parity/weave-20261126-065951-4l48qvly`）。
- チェック **15/15 通過**（`scripts/cloud/check.sh dist/Sa_weave.aex --depths 8,16,32`、
  結果 `local/check/Sa_weave-20261126-070110-wb8vmR`）。
  1080p 1枚あたり aexlo 実測 約 0.6〜1.0 秒。
- 原典とのクロスチェック（`local/xcheck/weave_ref.py`、原典 C++ の
  独立した float32 NumPy 転写 vs プレビュー出力）：
  - anime_pit（デフォルト）：max **1 LSB**、mean 0.00031 LSB、>1 LSB は 0 画素
  - 合成 alpha 画像（デフォルト／複合：Width 25・Gap 30・Depth 80・
    Offset 25・Amount 70／最難：Width 6・Gap 40・Depth 100・Offset 100）：
    いずれも max **0 LSB**
  - anime_pit（Width 64・Gap 0・Depth 0）：max **0 LSB**
- ネイティブプレビューの実測：1170×658 デフォルトで約 100〜130 ms/枚。
- 見た目確認：showcase 5枚（A/B/video/pit/yak）をデフォルトで描画し、
  市松状の上下交互・帯中央の盛り上がりと縁の落ち込み・帯方向の
  ずれを目視確認済み（拡大でも横帯／縦帯のセルの交互を確認）。

## YMM4 版

`crates/weave_ffi/`（C ABI cdylib）+ `ymm4/`（薄い C# プラグイン）で
YMM4 でも動く（Track 16 Spectral で確立した方式。詳細は
`ymm4/README.md` と `crates/weave_ffi/README.md`）。

パラメーターは AE 順の f64 スロットで渡す。色パラメーターは無いので、
AE パラメーター 5 個に対してスロットも 5 個：

| スロット | 名前 | 単位 | 既定値 |
| --- | --- | --- | --- |
| 0 | Strip Width | px | 18 |
| 1 | Gap | % | 12 |
| 2 | Depth | % | 45 |
| 3 | Strip Offset | % | 50 |
| 4 | Amount | % | 100 |

検証（この VM で実施）：

- FFI テスト **25/25 通過**（うち FFI 固有 5 件）：パリティフィクスチャ
  （test01/test02、パリティ TOML の 13 ケース）で ABI 出力が
  `effect::render` とビット一致（タイト＋パディング付きストライド）。
  比較は premultiplied 空間（Weave の出力 α はサンプルした元 α で、
  不透明フィクスチャでは straight と一致）。BGRA8 は Amount 0 で
  バイト往復が完全一致、float 経路とも一致。α=1/2 の premultiplied
  往復もビット一致。既定値補完（NULL・短い配列・余分な値）と
  エラーコード 4 種も確認。
- `cargo xwin build -p weave_ffi` で `weave_ffi.dll` を生成（警告なし、
  エクスポート 3 関数を確認）。
- C# は YMM4Lite 4.57.0.1 に対して **警告 0 / エラー 0** でビルドでき、
  `user\plugin\WeaveYmm4\` に `WeaveYmm4.dll` と `weave_ffi.dll` を配置済み。
- **YMM4 本体での表示・動作確認は未実施**（実機の Windows で要確認、
  リポジトリ全トラック共通）。
- AE 版との差：Strip Width のダウンスケール倍率（`ds`）は無し（常時
  フル解像度＝AE の `ds = 1` 相当）。織り目はフレーム左上が原点
  （AE 版はレイヤー座標固定なので、トリミング時は位相がずれる）。

## パラメータ

| # | 名前 | 型 | 範囲（valid / slider） | デフォルト | 備考 |
| --- | --- | --- | --- | --- | --- |
| 1 | Strip Width | float | 2–1000 / 2–80 | 18.0 | 帯の一辺 px。ダウンスンプルでスケール |
| 2 | Gap | % | 0–40 | 12 | 帯の縁の影の幅（pitch に対する割合） |
| 3 | Depth | % | 0–100 | 45 | 円筒陰影の強さ |
| 4 | Strip Offset | % | 0–100 | 50 | 帯方向のずれ量（pitch に対する割合、符号は帯ごとに交互） |
| 5 | Amount | % | 0–100 | 100 | 原画との premultiplied lerp |

## 制限

- After Effects 実機での動作は未検証（このリポジトリの全トラック共通）。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、Intel Xeon 2.3 GHz（Linux の仮想マシン）の 4 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。出力は全パターンで旧版とバイト単位で同じ（BGRA8 と RGBA32F の計 7 入力で確認）。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 23.33 | 2.23 | 1.52 | **15.34×** |
| StripWidth=2 | 22.36 | 5.53 | 2.72 | **8.21×** |
| StripWidth=100 | 22.32 | 1.82 | 1.36 | **16.45×** |
| Gap=0 | 21.91 | 2.15 | 1.50 | **14.62×** |
| Gap=40 | 22.61 | 2.15 | 1.54 | **14.68×** |
| Depth=0 | 21.97 | 2.10 | 1.47 | **14.93×** |
| Depth=100 | 22.38 | 2.17 | 1.48 | **15.15×** |
| StripOffset=0 | 22.58 | 2.17 | 1.52 | **14.90×** |
| StripOffset=100 | 22.82 | 2.20 | 1.52 | **15.02×** |
| Amount=0 | 24.03 | 2.75 | 0.36 | **66.81×** |
| Amount=50 | 23.54 | 2.71 | 1.96 | **11.99×** |
<!-- speed:end -->
