# stitch_ffi — Sa_stitch の C ABI（AE 以外のホスト向け）

`stitch_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/43_stitch/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_stitch_param_count(void);
int32_t  onmk_stitch_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_stitch_param_count` — パラメーターの **f64 スロット数（9）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_stitch_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
色パラメーターは R, G, B の 3 スロットに展開する（AE パラメーターは 7 個、
f64 スロットは 9 個）：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Stitch Size | 3〜1000 px | 12 |
| 1 | Thread Thickness | 0〜100（%） | 38 |
| 2 | Relief | 0〜100（%） | 55 |
| 3 | Top Strand Lift | 0〜100（%） | 12 |
| 4〜6 | Fabric Color (R, G, B) | 各 0〜1 | (240/255, 234/255, 220/255) |
| 7 | Fabric Opacity | 0〜100（%） | 100 |
| 8 | Amount | 0〜100（%） | 100 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 範囲外・非有限の値はコア側の `Settings::sanitized` が AE 境界と同じ規則で処理する。
- AE 境界にある解像度ダウンスケール係数（`ds`）はこの ABI には無い。
  AE 版では Stitch Size が `ds` 倍されるが、ホストはフルフレームを渡すため
  サイズは無倍率（AE の `ds = 1` 相当）で効く。AE のプレビュー（低解像度で
  `ds > 1`）とはステッチのピッチの効きが違うが、AE のフル解像度レンダーとは一致する。
- **格子の位相**: AE 版はセル格子をレイヤー座標に固定し、部分チェックアウトでも
  フル描画と一致させる。この ABI はフレーム全体専用で、格子は渡されたフレームの
  左上を原点とする。YMM4 ではアイテムのフレーム左上が原点になるため、模様は
  アイテムに付いて動く（AE でレイヤーをトリミングした状態とは位相が一致しない
  場合がある）。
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
（コアは隠れた色が可視画素へ混ざらない設計なので見た目には影響しない）。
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
cargo test --release -p stitch_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p stitch_ffi
# → target/x86_64-pc-windows-msvc/release/stitch_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
11 ケース＋非デフォルト Fabric Color の 1 ケース）で ABI 出力がコアの
`effect::render` とビット単位で一致すること、BGRA8 の往復（Amount 0 =
恒等パラメーターでのバイト完全一致・float 経路との一致）、α=1/2 での
premultiplied 往復（Stitch は出力 α を布との合成から決めるため、比較対象は
コア出力の premultiplied 化）、既定値補完（NULL・短い配列・余分な値）と
エラーコードを検証する。
