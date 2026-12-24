# abstraction_ffi — Abstraction の C ABI（AE 以外のホスト向け）

`abstraction_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが
使うのと同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/27_abstraction/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_abstraction_param_count(void);
int32_t  onmk_abstraction_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_abstraction_param_count` — パラメーターの **f64 スロット数（4）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_abstraction_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
このエフェクトには色・ポイントのパラメーターが無いので展開はなく、
AE パラメーター 4 個に対して f64 スロットも 4 個：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Smooth | 整数 0〜10（スライダー 0〜5、バイラテラル平坦化の反復回数） | 3 |
| 1 | Quantize | 0.25〜8（スライダー 0.25〜2、量子化ステップ数の倍率） | 1 |
| 2 | Edge | 0〜1.5（DoG の線の強さ） | 0.7 |
| 3 | Mix | 0〜100（%） | 100 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 変換は AE 境界（プラグインの `settings()`）と同一：Smooth は整数として
  有効範囲へ切り詰め（f64 スロットは 0 方向へ切り捨ててから）、Quantize と
  Edge は f64 で有効範囲にクランプしてから f32 へ狭め、Mix は f64 のまま
  100 で割って 0〜1 にクランプしてから f32 の分率にする。
  非有限の値の扱いはコア側の `Settings::sanitized` が AE 境界と同じ規則で行う。
- 既定値は `Settings::default()` から組み立てる。**Edge の既定には f32 化けが
  ある**：コアの既定は f32 の 0.7 で、f64 へ広げると 0.69999998807907104… に
  なる。AE ホストもプラグインが登録した `d.edge as f64` をそのまま返すので、
  スロットの既定はこの広げた値でなければならない（Track 67 の host_default
  規則。十進で 0.7 と書くと別の値になる）。Mix の既定 100 % は分率 1.0 と
  f32 で相互に正確なので化けない。
- **ダウンスケール係数（`ds`）はこの ABI には無いが、失うものも無い**：
  コアの σ とバイラテラル半径は AE 境界でも描画画素そのままで、ホストの
  縮小率で拡縮されない（effect.rs の冒頭コメント参照）。したがって YMM4 の
  フル解像度処理は AE のフル解像度レンダーと一致する。AE の間引きプレビュー
  で見た目が変わるのは、レイヤー自体が小さいからである。
- **平坦化と線はフレーム全体から計算する**：バイラテラルも DoG も近傍は
  局所的（半径 4 / σ 4）だが、AE 版はレイヤー全体をもらって部分描画を
  全体の結果から切り出す。この ABI はフルフレーム専用で、出力は AE の
  フルフレームレンダーとビット単位で一致する。YMM4 ではアイテムのフレームが
  母集団になる（AE ではレイヤー全体）点だけが違う。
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
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため 0 になる。
**このコアは色をアルファで重み付けせずに読む**（バイラテラルのガイドも DoG の
輝度も straight 色そのものから取る）ので、AE では完全に透明な画素の隠れた色も
近傍の平坦化と線に効くが、この ABI 経由では効かない（promist / anamorphic と
同型の注意点）。可視画素（α > 0）は正確に復元される。出力のアルファは入力のまま
（レイヤーの形は変わらない）。float 形式では HDR 値を切り捨てない。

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
cargo test --release -p abstraction_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p abstraction_ffi
# → target/x86_64-pc-windows-msvc/release/abstraction_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
4 ケース＝default / off / no_smooth / strong）で ABI 出力がコアの
`effect::render` とビット単位で一致すること、BGRA8 の往復（恒等パラメーター
Mix = 0 でのバイト往復・float 経路との一致）、α=1/2 での premultiplied 往復
（コアは入力アルファをそのまま通すため、比較対象はコア出力の premultiplied 化）、
既定値補完（NULL・短い配列・余分な値）とエラーコードを検証する。
フィクスチャは 1080p のまま実行する（バイラテラルが支配的に重く、
既定ケースで 1 レンダー約 19 秒〔開発 VM 実測〕かかるが、ラッパーは
寸法に依存しないため縮小はしていない）。
