# crosschroma_ffi — CrossChroma の C ABI（AE 以外のホスト向け）

`crosschroma_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/33_crosschroma/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_crosschroma_param_count(void);
int32_t  onmk_crosschroma_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_crosschroma_param_count` — パラメーターの **f64 スロット数（20）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_crosschroma_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
CrossChroma には色パラメーターが無いので、AE パラメーター 20 個が
f64 スロット 20 個に 1 対 1 で対応する：

| スロット | 名前 | 範囲（有効範囲） | 既定値 |
|---|---|---|---|
| 0 | Intensity | 0〜2000 px | 20 |
| 1 | Angle | −36000〜36000° | 90 |
| 2 | Steps | 1〜128（整数、0 方向へ切り捨て） | 8 |
| 3 | Routing（ポップアップ） | 1=Forward / 2=Backward / 3=Swap R/G / 4=Swap G/B / 5=Swap B/R / 6=Luminance / 7=Custom | 1 |
| 4 | Driver R（ポップアップ） | 1=R / 2=G / 3=B / 4=Luminance / 5=None | 2 |
| 5 | Driver G（ポップアップ） | 同上 | 3 |
| 6 | Driver B（ポップアップ） | 同上 | 1 |
| 7 | Edge Radius | 0〜256 px | 1 |
| 8 | Edge Gain | 0〜10000 % | 100 |
| 9 | Edge Gamma | 0.05〜10 | 1 |
| 10 | Modulation（ポップアップ） | 1=Remaining / 2=Driver / 3=Self / 4=Luminance / 5=None / 6=Custom | 1 |
| 11 | Mod R（ポップアップ） | 1=R / 2=G / 3=B / 4=Luminance / 5=None | 3 |
| 12 | Mod G（ポップアップ） | 同上 | 1 |
| 13 | Mod B（ポップアップ） | 同上 | 2 |
| 14 | Invert Modulation（チェックボックス） | 0 / 1（0 以外はオン） | 0 |
| 15 | Blur | 0〜400 % | 0 |
| 16 | Morphology | −100〜100 % | 0 |
| 17 | Filter Radius | 0〜256 px | 2 |
| 18 | Iterations | 0〜16（0 で恒等、整数、0 方向へ切り捨て） | 1 |
| 19 | Mix | 0〜100 % | 100 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 変換は AE 境界（`crosschroma_plugin` の `settings()`）と同一：すべて f64 で計算し、
  有効範囲でクランプしてから f32 へ落とす。% スロットは 100 で割ってからクランプ、
  ポップアップはコア自身の `from_popup` を通す。範囲外・非有限の値の最終処理は
  コア側の `Settings::sanitized` が AE 境界と同じ規則で行う。
- AE 境界にある解像度ダウンスケール係数（`ds`）はこの ABI には無いが、CrossChroma の
  距離パラメーターは AE 境界でもレンダリング済みピクセル単位で `ds` の影響を受けない
  （プラグインの仕様）ため、ABI で失うものはない。ホストはフルフレームを渡す。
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
f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため 0 になる。
CrossChroma のコアは元々 premultiplied 空間でサンプリングし、サンプルした
タップの α が `ALPHA_EPSILON`（1e-6）以下なら中心画素の値で置き換える設計
（隠れた色が輪郭の外へ漏れない）なので、この変換で見た目が変わることはない。
アルファはコアが一切動かさない（出力 α ＝ 中心画素の入力 α）。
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
cargo test --release -p crosschroma_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p crosschroma_ffi
# → target/x86_64-pc-windows-msvc/release/crosschroma_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
12 ケース）で ABI 出力がコアの `effect::render` とビット単位で一致すること、
BGRA8 の往復（Mix=0 での恒等・float 経路との一致）、α=1/2 での
premultiplied 往復（比較対象はコア出力の premultiplied 化）、
既定値補完（NULL・短い配列・余分な値）とエラーコードを検証する。
