# fastsharp_ffi — Sa_fastsharp の C ABI（AE 以外のホスト向け）

`fastsharp_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/86_fastsharp/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` / Track 38 の `sikiiti_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_fastsharp_param_count(void);
int32_t  onmk_fastsharp_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_fastsharp_param_count` — パラメーターの **f64 スロット数（4）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_fastsharp_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる
（色・ポイントパラメーターは無いので AE パラメーター 4 個 = 4 スロット）：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Amount | 0〜400（%） | 100 |
| 1 | Radius | 0〜50（px） | 2 |
| 2 | Threshold | 0〜255（レベル） | 0 |
| 3 | Luminance Only | 0 / 1 | 1 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 範囲外・非有限の値はコア側の `Settings::sanitized` が AE 境界と同じ規則で処理する。
- AE 境界にある解像度ダウンスケール係数（`ds`）はこの ABI には無い。
  Fastsharp の Radius は `ds` で効きが変わりうるパラメーターだが、YMM4 は
  常時フル解像度で描画するため、この点で見た目の差は生じない。
- **近傍とマージン**: Fastsharp は近傍を読むエフェクトで、この ABI は
  渡されたバッファを「フレーム全体」として扱い、端は clamp（端画素の複製）
  する。AE 版のようなマージン付き部分描画は ABI に無い。ホストが
  部分領域だけを渡すと、その境界で clamp が効いて AE 版と見た目が
  変わるため、フレーム全体を渡すこと。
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
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため 0 になる
（シャープネスは straight な色に対して行うというリポジトリのアルファ契約どおり。
アルファ自体は無変更で通過する）。float 形式では HDR 値を切り捨てない。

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
cargo test --release -p fastsharp_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p fastsharp_ffi
# → target/x86_64-pc-windows-msvc/release/fastsharp_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
6 ケース＝default / strong / threshold / perchannel / maxradius / passthrough、
パディング 0 と 64 の 2 種）で ABI 出力がコアの `effect::render` とビット単位で
一致すること、BGRA8 の往復（Amount 0 でのバイト一致・不透明画素での float 経路
との一致）、float premultiplied α=1/2 での往復（パススルーの恒等性と、
強設定での「premult(コア出力)」との一致）、既定値補完（NULL・短い配列・
余分な値）とエラーコードを検証する。
