# repeat_ffi — Sa_repeat の C ABI（AE 以外のホスト向け）

`repeat_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/65_repeat/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_repeat_param_count(void);
int32_t  onmk_repeat_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_repeat_param_count` — パラメーターの **f64 スロット数（11）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_repeat_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
ポイント（Anchor）は X, Y の 2 スロットに展開するので、
AE パラメーター 10 個に対して f64 スロットは 11 個：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Copies | 1〜256（AE スライダーは 1〜64） | 5 |
| 1 | Offset X | ±30000 px（AE スライダーは ±500） | 60 |
| 2 | Offset Y | ±30000 px（AE スライダーは ±500） | 0 |
| 3 | Rotation | 度 | 0 |
| 4 | Scale | 0〜1000 %（AE スライダーは 0〜200） | 100 |
| 5 | Anchor X | フレーム画素 | フレーム幅 / 2 |
| 6 | Anchor Y | フレーム画素 | フレーム高さ / 2 |
| 7 | Start Opacity | 0〜100 % | 100 |
| 8 | End Opacity | 0〜100 % | 100 |
| 9 | Stacking | ポップアップ値（1 = Copies Behind、2 = Copies In Front） | 1 |
| 10 | Sampling | ポップアップ値（1 = Nearest、2 = Bilinear） | 2 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 既定値はコアの `Settings::default()` から組み立てる（手書きの写経はしない）。
  ただし Anchor だけは例外：コア側の既定値は (0, 0) のプレースホルダで、
  本当の既定は「レイヤー中心」でありホストしか知らない（AE のポイント
  パラメーターの既定はレイヤーの 50 % / 50 %、プレビューも画像中心を
  代入する）。この ABI では渡されたフレームの中心 (幅/2, 高さ/2) を
  既定として具体化する。C# 側は Anchor をフレーム寸法に対する割合（%）で
  持ち、プロセッサが画素へ変換して常に明示的に渡す。
- Rotation は AE 境界と同じく `ae_detmath::to_radians` で変換する
  （AE 版・プレビュー・この ABI でビット一致する）。
- Copies は AE 境界では整数スライダー。この ABI では f64 で受け、
  0 方向へ切り捨ててからコアが 1〜256 にクランプする
  （整数で渡せば AE と同一になる）。
- Stacking / Sampling は 1 始まりのポップアップ値をそのまま f64 で渡す。
  コアの `from_popup` が解釈する（未知の値は既定に倒れる、AE 境界と同じ）。
- 範囲外・非有限の値はコア側の `Settings::sanitized` が AE 境界と同じ規則で
  処理する（不透明度は原典どおり sanitized ではクランプせず、スタック構築時の
  lerp 結果でクランプする）。
- AE 境界にある解像度ダウンスケール係数（`ds`）はこの ABI には無い。
  AE 版では Offset X / Y が軸ごとの `ds` 倍されるが、ホストはフルフレームを
  渡すためオフセットは無倍率（AE の `ds = 1` 相当）で効く。Anchor は AE 境界
  でも `ds` 倍されない（ポイントはバッファ座標で届くため）ので差はない。
  AE のプレビュー（低解像度で `ds > 1`）とはコピーの間隔の効きが違うが、
  AE のフル解像度レンダーとは一致する。
- **座標系とアンカリング**: AE 版はレイヤー座標で描画し、SmartRender の
  部分チェックアウト（`render_region_at` + 原点）でもコピーの配置が
  レイヤー全体に対して固定される。この ABI はフレーム全体専用で、
  渡されたフレームの左上を原点とし、コピーはフレーム座標に配置される。
  YMM4 ではアイテムのフレームが座標系になるため、コピーはアイテムに
  付いて動く（AE でレイヤーをトリミング／移動した状態とは配置が
  一致しない場合がある）。
- **非対称チェックアウトマージンは ABI に現れない**: Track 65 が kit に
  追加した辺ごとの入力拡大（`Settings::checkout_margins` /
  `pre_render_with_edge_margins`）は、AE の SmartPreRender が「どの範囲の
  入力を要求するか」を決める仕組みであり、フルフレーム描画そのものの
  算術には参加しない。この FFI は `effect::render`（フルフレーム）を
  そのまま呼ぶため、マージンの非対称性は出力に影響しない（テストで
  フルフレーム描画とのビット一致として固定している）。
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
Repeat のコアは入力を自分で premultiplied 化してから合成するため、隠れた色が
可視画素へ混ざることはない。float 形式では HDR 値を切り捨てない。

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
cargo test --release -p repeat_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p repeat_ffi
# → target/x86_64-pc-windows-msvc/release/repeat_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
14 ケース）で ABI 出力がコアの `effect::render` とビット単位で一致すること
（比較は premultiplied 空間。Repeat の出力 α はコピースタックの累積カバレッジ
として自分で計算するため、フレーム端などコピーが覆わない場所では 1 未満に
なる）、BGRA8 の往復（Copies 1 = 恒等パラメーターでのバイト完全一致・
float 経路との一致）、α=1/2 での premultiplied 往復（比較対象は入力ではなく
コア出力の premultiplied 化）、既定値補完（NULL・短い配列・余分な値）と
エラーコードを検証する。
