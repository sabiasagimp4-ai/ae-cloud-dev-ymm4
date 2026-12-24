# centroidblur_ffi — CentroidBlur の C ABI（AE 以外のホスト向け）

`centroidblur_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/31_centroidblur/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_centroidblur_param_count(void);
int32_t  onmk_centroidblur_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_centroidblur_param_count` — パラメーターの **f64 スロット数（5）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_centroidblur_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
色・ポイントのパラメーターは無いので展開はなく、AE パラメーター 5 個に
対して f64 スロットも 5 個：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Radius | 0〜240（px） | 30 |
| 1 | Iterations | 0〜128 | 8 |
| 2 | Strength | 0〜10 | 1 |
| 3 | Edge Pin | 0〜100（%） | 100 |
| 4 | Mix | 0〜100（%） | 100 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 変換は AE 境界（`centroidblur_plugin::settings()`）と同一：Radius / Strength は
  f64 で有効範囲にクランプしてから f32 へ狭める（巨大な有限値を先に狭めると
  無限大になり既定値へ落ちてしまうため、順序が効く）。Iterations は整数
  スライダーなので 0 方向へ切り捨ててから 0〜128 にクランプする（端数を持つ値は
  補間するホストからしか来ない）。Edge Pin / Mix は f64 で 100 で割り 0〜1 に
  クランプしてから f32 へ狭める（コアは割合で保持する）。
  非有限値は NaN のまま残り、コアの `Settings::sanitized` が既定値へ落とす。
- 既定値は全て f32 でも f64 でも正確（30 / 8 / 1 / 100 / 100）で、f32 広げ
  （Track 67 の host_default 問題）によるずれは無い。Edge Pin / Mix の既定
  スロットはコアの f32 割合を f32 のまま 100 倍したもので、AE がスライダー
  既定として登録する値と一致する。
- **ダウンスケール係数 `ds` の差は無い**：Radius と歩幅上限は AE 境界でも
  ホストのダウンスケールで拡縮されない（レンダリング画素が定義）。ABI に
  `ds` が無くても失うものはなく、同じ画素に対しては AE のフル解像度レンダーと
  ビット一致する。ただし母集団は違う：AE はレイヤー全体をレンダーして
  切り出すが、この ABI は渡されたフレーム全体が母集団になる（重心場は
  フレーム全体から計算する）。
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
この層が担う。

**隠れた色（promist 型）**：このコアは straight な色を α で重み付けせずに
読む。重心の重みは straight 色の輝度（α は無視）から作り、最終サンプルも
straight RGB を双線形で引くため、AE 版では α=0 の画素の隠れた色が重心場へ
効き、可視画素のサンプル先にも入りうる。premultiplied からは隠れた色が
復元できず 0 になるため、完全透明な領域の近くでは重心場と変形が AE 版と
食い違いうる。α>0 の画素は正確に復元される。なお出力 α 自体は入力 α の
素通しで、コアが α を作り直すことはない。float 形式では HDR 値を切り捨てない。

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
cargo test --release -p centroidblur_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p centroidblur_ffi
# → target/x86_64-pc-windows-msvc/release/centroidblur_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
4 ケース＝default / off / unpinned / strong）で ABI 出力が
コアの `effect::render` とビット単位で一致すること、BGRA8 の往復
（Mix 0 の恒等・float 経路との一致）、α=1/2 での premultiplied 往復
（比較対象はコア出力の premultiplied 化）、既定値補完（NULL・短い配列・
余分な値）とエラーコードを検証する。
