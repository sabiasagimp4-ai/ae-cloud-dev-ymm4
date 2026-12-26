# Track 43: Sa_stitch（クロスステッチ刺繍化）

画像をクロスステッチのグリッドに分解し、各セルを2本の斜め糸の「X」で描く
エフェクト。糸の色はセル中心のサンプル色。糸が覆わない場所は後ろの布
（Fabric）が透ける。元の Sabia_effects / Sa_Plugins パックの Sa_stitch
（`Sa_stitchMath.h` + `Sa_stitch.cpp`）の移植。

## 仕様

| 項目 | 値 |
| --- | --- |
| 表示名 | `Sa_stitch` |
| カテゴリ | `ONMK` |
| マッチ名 | `ONMK Sa_stitch` |
| パラメータ | 7（原典の UI 順そのまま） |
| 入力 | 1（追加レイヤー・複数時刻とも不要） |
| チェックアウト拡大 | 描画マージン = ceil(Size) + 1（上下左右） |

## パイプライン（画素ごと、原典の内側ループそのまま）

1. セル割当：`fx = floor(px / size)`、セル中心 `(fx+0.5)*size` を
   エッジクランプ付き nearest でサンプル（premultiplied）。
   セル内座標 `u, v ∈ [0,1)`。
2. 2本の糸への垂直距離：`d_back = |u−v|/√2`（「\」）、
   `d_slash = |u+v−1|/√2`（「/」）。垂直距離を使うので、糸の幅は
   Thickness の指定どおりになる（√2 倍にならない）。
3. カバレッジ：`cov = clamp01(max(1 − smoothstep(lo, hw, d)))`、
   `hw = thickness/2`、`soft = 1/size`、`lo = hw − soft`。
   soft は「1ピクセルのアンチエイリアス」をセル単位で表したもの。
4. 陰影は「上にある糸」だけで決まる：`/` が上（`d_slash <= d_back`）。
   `t = clamp01(d_top / hw)`、`round = sqrt(1 − t²)`（丸い糸の断面）、
   `shade = clamp01(lerp(1 − relief, 1, round) + toplift * round)`。
5. 合成（premultiplied）：`ta = centre.a * cov`、
   `p.rgb = centre.rgb * cov * shade + fabric.rgb * (1 − clamp01(ta))`、
   `p.a = clamp01(ta + fabric.a * (1 − clamp01(ta)))`。
   布は Fabric Color × Fabric Opacity で premultiply 済み。
6. Amount < 1 のとき、入力画素（premultiplied）と全チャンネルを lerp。

## 再現した原典の癖・規約

- **`lo` は 0 でクランプしない**：細い糸（hw < soft）では `lo < 0` になり、
  中心線でもカバレッジが 1 未満になる。これが原典の見た目。
- **糸の rgb には cov も掛かる**：通常の over 合成と違い、糸の
  premultiplied rgb は `* cov * shade`、布の減衰は `1 − ta` 側だけ。
  非対称だが原典どおり。
- **穴は穴のまま**：糸の alpha は中心サンプルの alpha × cov なので、
  透明なセルの上に不透明な糸は乗らない。
- **セル格子は絶対座標に固定**：region 描画でもフル描画の切り取りと
  一致する（kit の absolute-coordinate region 描画を使用）。
- Stitch Size はダウンスンプル係数（x/y 平均）でスケールする（原典どおり）。

## 精度についての注記（原典との差異）

ジオメトリは f64 で計算する（このリポジトリの移植規約）。使う超越関数は
sqrt のみで、これは IEEE 正確なので ae_detmath への経由は不要。
原典（float32）との差は、float32 では表せない値が作る razor edge に限る：
セル中心の正確なタイ（`d_slash == d_back`）では、float32 の `1/size` の
丸めで上下が反転し、Top Strand Lift 分だけ明るさが変わる画素が
セル中心の最大 2×2 に現れうる。float64 の参照転写とは全画素 0 LSB で
一致することを確認済み（下記）。

## 計算量

画素ごとに定数時間（サンプル1回＋数回の smoothstep/sqrt）。並列は行バンド分割で、worker 数に依存しない。

## 検証

- プレビューテスト **22/22 通過**（`cargo test --release --locked -p stitch_preview`）：
  原典 `test_math.cpp` の全9節を移植（垂直幅、丸糸の陰影、上の糸、
  X のカバレッジ、セル割当ほか）、設定の sanitize、Amount 0 = 入力一致、
  透明部から布が透ける、セル中心画素の厳密値、穴は穴のまま、
  worker invariance（1/2/3/8）、region = フル描画の切り取り、
  layer origin 付き region、HDR/NaN の有限性。
- パリティ **22/22 bit-identical**（`scripts/cloud/parity.py stitch`、
  11ケース × test01/test02 1920×1080、結果
  `local/parity/stitch-20261126-064319-8kygpbvy`）。
- チェック **15/15 通過**（`scripts/cloud/check.sh dist/Sa_stitch.aex --depths 8,16,32`、
  結果 `local/check/Sa_stitch-20261126-064357-CFUwBs`）。
  1080p 1枚あたり aexlo 実測 約 0.34〜0.70 秒。
- 原典とのクロスチェック（`local/xcheck/stitch_ref.py`、原典 C++ の
  独立した float32 NumPy 転写 vs プレビュー出力）：
  - anime_pit（デフォルト）：max **1 LSB**、mean 0.00043 LSB、>1 LSB は 0 画素
  - 合成 alpha 画像（デフォルト／細糸 Size 3 = `lo` 負のケース）：max **0 LSB**
  - 非デフォルト複合（Fabric Color 変更・Fabric Opacity 50・Amount 70・
    Thickness 90・Size 7）：max 17 LSB、ただし差分はセル中心の
    タイ画素（x,y ≡ 中心の 2×2）に限定され、float64 転写では **0 LSB** —
    上記 razor edge の実証。
- ネイティブプレビューの実測：1170×658 デフォルトで約 25〜80 ms/枚。
- 見た目確認：showcase 5枚（A/B/video/pit/yak）をデフォルトで描画し、
  X 字の糸・布の隙間・交差部の持ち上がりを目視確認済み。

## YMM4 版

`crates/stitch_ffi/`（C ABI cdylib）+ `ymm4/`（薄い C# プラグイン）で
YMM4 でも動く（Track 16 Spectral で確立した方式。詳細は
`ymm4/README.md` と `crates/stitch_ffi/README.md`）。

パラメーターは AE 順の f64 スロットで渡す。色は R, G, B の3スロットに
展開するので、AE パラメーター 7 個に対してスロットは 9 個：

| スロット | 名前 | 単位 | 既定値 |
| --- | --- | --- | --- |
| 0 | Stitch Size | px | 12 |
| 1 | Thread Thickness | % | 38 |
| 2 | Relief | % | 55 |
| 3 | Top Strand Lift | % | 12 |
| 4–6 | Fabric Color (R, G, B) | 0–1 | (240/255, 234/255, 220/255) |
| 7 | Fabric Opacity | % | 100 |
| 8 | Amount | % | 100 |

検証（この VM で実施）：

- FFI テスト **24/24 通過**（うち FFI 固有 5 件）：パリティフィクスチャ
  （test01/test02、パリティ TOML の 11 ケース＋非デフォルト Fabric Color の
  1 ケース）で ABI 出力が `effect::render` とビット一致
  （タイト＋パディング付きストライド）。比較は premultiplied 空間
  （Stitch は出力 α を布との合成から決めるため、Fabric Opacity < 100 では
  不透明入力でも α < 1 になる）。BGRA8 は Amount 0 でバイト往復が完全一致、
  float 経路とも一致。α=1/2 の premultiplied 往復もビット一致。
  既定値補完（NULL・短い配列・余分な値）とエラーコード 4 種も確認。
- `cargo xwin build -p stitch_ffi` で `stitch_ffi.dll` を生成（警告なし、
  エクスポート 3 関数を確認）。
- C# は YMM4Lite 4.57.0.1 に対して **警告 0 / エラー 0** でビルドでき、
  `user\plugin\StitchYmm4\` に `StitchYmm4.dll` と `stitch_ffi.dll` を配置済み。
- **YMM4 本体での表示・動作確認は未実施**（実機の Windows で要確認、
  リポジトリ全トラック共通）。
- AE 版との差：Stitch Size のダウンスケール倍率（`ds`）は無し（常時
  フル解像度＝AE の `ds = 1` 相当）。セル格子はフレーム左上が原点
  （AE 版はレイヤー座標固定なので、トリミング時は位相がずれる）。

## パラメータ

| # | 名前 | 型 | 範囲（valid / slider） | デフォルト | 備考 |
| --- | --- | --- | --- | --- | --- |
| 1 | Stitch Size | float | 3–1000 / 3–60 | 12.0 | セルの一辺 px。ダウンスンプルでスケール |
| 2 | Thread Thickness | % | 0–100（0 で糸なし） | 38 | 糸の幅（セルの割合、垂直距離基準） |
| 3 | Relief | % | 0–100 | 55 | 糸の丸みの強さ |
| 4 | Top Strand Lift | % | 0–100 / 0–50 | 12 | 上の糸の追加の明るさ（round に比例） |
| 5 | Fabric Color | color | — | (240, 234, 220) | 布の色 |
| 6 | Fabric Opacity | % | 0–100 | 100 | 0 で布が消え、糸だけの overlay になる |
| 7 | Amount | % | 0–100 | 100 | 原画との premultiplied lerp |

## 制限

- After Effects 実機での動作は未検証（このリポジトリの全トラック共通）。
- Fabric Color の非デフォルト値は aexlo に色パラメータの確立した綴りが
  ないため、パリティではなくプレビューテスト＋クロスチェックで担保。
- 原典の恒久サフィックス等の命名差異なし。表示名は原典どおり `Sa_stitch`。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、Intel Xeon 2.3 GHz（Linux の仮想マシン）の 4 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。出力は全パターンで旧版とバイト単位で同じ（BGRA8 と RGBA32F の計 7 入力で確認）。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 18.92 | 0.75 | 0.88 | **21.53×** |
| StitchSize=3 | 16.62 | 0.74 | 0.94 | **17.71×** |
| StitchSize=60 | 17.90 | 0.68 | 0.91 | **19.67×** |
| Thickness=10 | 13.40 | 0.55 | 0.69 | **19.33×** |
| Thickness=100 | 19.13 | 0.64 | 0.81 | **23.74×** |
| Relief=0 | 17.52 | 0.57 | 0.73 | **24.03×** |
| Relief=100 | 17.57 | 0.59 | 0.72 | **24.38×** |
| TopLift=0 | 17.69 | 0.70 | 0.78 | **22.54×** |
| TopLift=100 | 18.38 | 0.67 | 0.79 | **23.17×** |
| FabricOpacity=0 | 17.70 | 0.63 | 0.79 | **22.34×** |
| FabricOpacity=50 | 17.57 | 0.70 | 0.81 | **21.77×** |
| Amount=0 | 19.42 | 0.92 | 0.94 | **20.64×** |
| Amount=50 | 19.33 | 2.47 | 1.80 | **10.74×** |
<!-- speed:end -->
