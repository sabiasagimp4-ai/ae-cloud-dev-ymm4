# anamorphic_ffi — Anamorphic の C ABI（AE 以外のホスト向け）

`anamorphic_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/15_anamorphic/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_anamorphic_param_count(void);
int32_t  onmk_anamorphic_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_anamorphic_param_count` — パラメーターの **f64 スロット数（5）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_anamorphic_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
このエフェクトには色・ポイントのパラメーターが無いので展開はなく、
AE パラメーター 5 個に対して f64 スロットも 5 個：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Threshold | 0〜2 | 0.74 |
| 1 | Streak Intensity | 0〜10 | 0.55 |
| 2 | Streak Length | 0〜500 | 55 |
| 3 | Bokeh Intensity | 0〜10 | 0.45 |
| 4 | Bokeh Aspect | 0〜1 | 0.25714287（= 1.8 / 7） |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 既定値はコアの `Settings::default()` から組み立てる。コアは全パラメーターを
  f32 で持つため、スロットは f32 既定値を f64 に広げたものになり、AE ホストが
  未操作スライダーについて渡す値（`PF_FloatSliderDef.dephault` は f32）と一致する。
  特に Bokeh Aspect の既定は f32 の `1.8 / 7` を広げた 0.2571428418159485 で、
  f64 の `1.8 / 7`（0.257142857142857…）とは f32 化けの分だけ違う。
- 範囲外・非有限の値はコア側の `Settings::sanitized` が AE 境界と同じ規則で処理する。
- σ は AE 境界でも描画画素そのまま（ダウンスケール係数 `ds` で拡縮されない）ため、
  この ABI に倍率の概念は無く、失われるものはない。ただし解像度が変われば
  同じ σ でも相対的な効きは変わる（AE でレイヤー寸法が変わる場合と同じ）。
- ストリークはフレーム端まで届くため、AE 版はレイヤー全体を描いて切り出す。
  この ABI はフルフレーム専用なので、YMM4 ではアイテムのフレームが母集団になる
  （アイテムがフレーム全体でない場合、ストリークの届く範囲はアイテム内に限られる）。
- スキーマはホスト側（C# のプロパティ宣言）に写像する。理由：YMM4 のパラメーター
  編集 UI はコンパイル時に実プロパティと属性が要るため、実行時スキーマからは生成できない。
  版・個数の照合が DLL とプラグインの食い違いを検出する安全弁。

## ピクセル形式

| 値 | 形式 | バイト順 | α |
|---|---|---|---|
| 0 | `ONMK_FORMAT_BGRA8_PREMULT` | B,G,R,A の 4 バイト/画素 | premultiplied |
| 1 | `ONMK_FORMAT_RGBA32F_PREMULT` | R,G,B,A の f32 4 成分/画素 | premultiplied |

Direct2D が YMM4 プロセッサへ渡す形式（`B8G8R8A8_UNorm` /
`R32G32B32A32_Float`、ともに premultiplied）に合わせた。コアは straight α の
sRGB 符号化 f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。コアはアルファを変更しない（有限化と 0〜1 への切り捨てのみ）ので、
出力 α は入力 α のままになる。

注意：α=0 の画素の隠れた色は premultiplied からは復元できないため 0 になる。
コアのブライトパスは透明画素の色も輝度として読む設計（AE 版では隠れた色が
ストリークを引く）なので、完全に透明で色だけ明るい画素については AE 版と
結果が変わりうる。可視画素（α>0）については復元が正確で影響しない。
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
cargo test --release -p anamorphic_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p anamorphic_ffi
# → target/x86_64-pc-windows-msvc/release/anamorphic_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
4 ケース＝default / off / streak_off / strong）で ABI 出力がコアの
`effect::render` とビット単位で一致すること、BGRA8 の往復（両ゲイン 0 の
恒等・float 経路との一致）、α=1/2 での premultiplied 往復（比較対象は
コア出力の premultiplied 化）、既定値補完（NULL・短い配列・余分な値）と
エラーコードを検証する。
