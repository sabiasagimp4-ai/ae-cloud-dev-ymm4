# lic_ffi — Line Integral Convolution の C ABI（AE 以外のホスト向け）

`lic_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/12_lic/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` / Track 49 の `xdog_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_lic_param_count(void);
int32_t  onmk_lic_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_lic_param_count` — パラメーターの **f64 スロット数（10）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_lic_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
このエフェクトには色・ポイントパラメーターが無いので、AE パラメーター数と
f64 スロット数は一致する（10 個）：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Texture（ポップアップ、1 始まり: 1=Noise / 2=Image / 3=Noise on Image） | 1〜3 | 3 |
| 1 | Length R（px、片側） | 0〜200 | 6 |
| 2 | Length G（px、片側） | 0〜200 | 12 |
| 3 | Length B（px、片側） | 0〜200 | 20 |
| 4 | Length Scale（%） | 0〜400 | 100 |
| 5 | Grain Size（px） | 0.5〜20 | 1 |
| 6 | Contrast（%） | 0〜400 | 100 |
| 7 | Flow Smoothing（px） | 0〜20 | 2 |
| 8 | Seed（整数） | −100000〜100000 | 0 |
| 9 | Mix（%） | 0〜100 | 100 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 変換は AE 境界（プラグインの `settings()`、プレビューの `parse_settings`）と
  同じ規則：浮動小数点は f32 に狭めてから使い、% は f32 のまま 100 で割り、
  ポップアップと Seed は 0 方向へ切り捨てて整数化する（Seed はその後クランプ）。
  範囲外・非有限の値はコア側の `Settings::sanitized` が AE 境界と同じ規則で処理する。
- AE 境界にある解像度ダウンスケール係数（`ds`）はこの ABI には無い。
  ホストはフルフレームを渡すため、長さ・粒・Flow Smoothing は無倍率
  （AE の `ds = 1` 相当）で効く。AE のプレビュー（低解像度）とは線の太さの
  効きが違うが、AE のフル解像度レンダーとは一致する。
- スキーマはホスト側（C# のプロパティ宣言）に写像する。理由：YMM4 のパラメーター
  編集 UI はコンパイル時に実プロパティと属性が要るため、実行時スキーマからは生成できない。
  版・個数の照合が DLL とプラグインの食い違いを検出する安全弁。

## 全体依存とアンカー（AE 版との仕様差）

LIC は画像全体に依存するエフェクトである。流れ場（構造テンソル）は入力画像
自身の輪郭から作られ、流線はその場をたどり、ノイズの升目は画像座標に固定される。
第 2 レイヤー入力も時刻入力も無いので、無状態 ABI のままで表現できる。
ただし母集団が違う：AE 版はレイヤー全体が母集団で、部分レンダーでも余白と
レイヤー上の位置を受け取って全体レンダーと同じ画素を返す。この ABI は
フルフレーム専用で、**ホストが渡したフレーム全体が母集団**になる。
YMM4 ではアイテムのフレームが母集団になるため、アイテムがフレーム全体でない
場合、流れ場・流線・ノイズの升目の位相は AE のレイヤー基準とは原点が異なる。
フレーム全体を渡せば出力は `effect::render` とビット単位で一致する。

## ピクセル形式

| 値 | 形式 | バイト順 | α |
|---|---|---|---|
| 0 | `ONMK_FORMAT_BGRA8_PREMULT` | B,G,R,A の 4 バイト/画素 | premultiplied |
| 1 | `ONMK_FORMAT_RGBA32F_PREMULT` | R,G,B,A の f32 4 成分/画素 | premultiplied |

Direct2D が YMM4 プロセッサへ渡す形式（`B8G8R8A8_UNorm` /
`R32G32B32A32_Float`、ともに premultiplied）に合わせた。コアは straight α の
sRGB 符号化 f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため 0 になる
（コアは画像テクスチャを自前で乗算済みにし、透明画素の色が平均へ混ざらない
設計なので、隠れた色を落とすことはコア自身の扱いと一致する）。
float 形式では HDR 値を切り捨てない。

## メモリ契約

- ストライドはバイト単位。タイトな行サイズ以上であること（余分はパディングとして読み飛ばす）。
  float 形式では 4 の倍数であること。
- バッファの必要サイズは `stride * (height - 1) + width * bytes_per_pixel`。
- `in_ptr == out_ptr`（インプレース）可。入力は全量を読み切ってから出力する。
- float 形式のポインタは 4 バイト境界に整列していること
  （Direct2D の Map が返す Pitch はこの条件を満たす）。
- 幅・高さは 1〜32768。

## ステータスコード

| 値 | 意味 |
|---|---|
| 0 | 成功 |
| -1 | in/out のいずれかが NULL |
| -2 | 幅・高さが範囲外 |
| -3 | 未知の形式 |
| -4 | ストライド不足（または float で 4 の倍数でない） |
| -100 | コアが panic した（出力バッファの内容は不定） |

## スレッド安全性

ラッパーは無状態で、コアは (画像, パラメーター) の純粋関数。どのスレッドからでも、
同時に複数呼んでもよい。panic は境界で捕捉し、C ABI の外へは出さない。

## ビルドと検証

```sh
cargo test --release -p lic_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p lic_ffi
# → target/x86_64-pc-windows-msvc/release/lic_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
7 ケース＝default / noise_reversed_20_12_6 / image_smear_scale200 /
image_blue_only_fractional / grain3_contrast150_seed42 / smoothing6_mix40 /
noise_raw_length0）で ABI 出力がコアの `effect::render` とビット単位で
一致すること、BGRA8 の往復（Mix 0 の恒等・float 経路との一致）、
α=1/2 での premultiplied 往復（LIC は入力 α を保持し、色はデコードした
straight 画像から決めるため、比較対象はコア出力の premultiplied 化）、
既定値補完（NULL・短い配列・余分な値）とエラーコードを検証する。
