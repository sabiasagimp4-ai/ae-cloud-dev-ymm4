# l0_gradient_ffi — L0 Gradient Minimization の C ABI（AE 以外のホスト向け）

`l0_gradient_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/13_l0_gradient/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_l0_gradient_param_count(void);
int32_t  onmk_l0_gradient_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_l0_gradient_param_count` — パラメーターの **f64 スロット数（4）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_l0_gradient_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
色・ポイントのパラメーターは無いので展開はなく、AE パラメーター 4 個に
対して f64 スロットも 4 個：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Lambda R | 0〜1 | 0.002 |
| 1 | Lambda G | 0〜1 | 0.01 |
| 2 | Lambda B | 0〜1 | 0.04 |
| 3 | Lambda Scale | 0〜1000（%） | 100 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 範囲外・非有限の値はコア側の `Settings::sanitized` が AE 境界と同じ規則で処理する。
- 変換は AE 境界（プラグインの `settings()`、プレビューの `parse_settings`）と
  1 対 1 で対応する：λ は f32 に丸め、Lambda Scale は f32 に丸めてから 100 で
  割ってコアの倍率（分率）にする。既定値もコアの `Settings::default()` から
  組み立てる。AE 側のスライダー既定値は同じ f32 の λ を広げて登録されるため、
  f32 化けによる既定値のずれは起きない。
- ダウンスケール係数（`ds`）はこの ABI には無いし、このエフェクトでは AE 側でも
  λ は `ds` で拡縮されない（λ は画素勾配へのしきい値）。ただし AE の 1/2・1/4
  画質では縮小で勾配が大きくなる分だけ見た目が少し変わる。YMM4 は常時フル解像度
  なので、一致するのは AE のフル解像度レンダーである。
- スキーマはホスト側（C# のプロパティ宣言）に写像する。理由：YMM4 のパラメーター
  編集 UI はコンパイル時に実プロパティと属性が要るため、実行時スキーマからは生成できない。
  版・個数の照合が DLL とプラグインの食い違いを検出する安全弁。

## 全体依存性（AE 版との仕様差として明記）

L0 平滑化は画像全体の最適化（周期境界の FFT ソルバー）で、**全画素の結果が
フレーム全体に依存する**。AE 版はレイヤー全体を入力にもらって全体を計算し、
要求範囲を切り出す。この ABI はフルフレーム専用で、出力は同じ画素に対する
AE のフルフレームレンダーとビット単位で一致する。したがって YMM4 では
**アイテムのフレームが平滑化の母集団**になる：アイテムがフレーム全体でない
場合、AE でレイヤー全体にかけるのとは結果が異なる（周期境界の効き方も
フレーム端どうしになる）。これは隠さず仕様として書いておく。

## ピクセル形式

| 値 | 形式 | バイト順 | α |
|---|---|---|---|
| 0 | `ONMK_FORMAT_BGRA8_PREMULT` | B,G,R,A の 4 バイト/画素 | premultiplied |
| 1 | `ONMK_FORMAT_RGBA32F_PREMULT` | R,G,B,A の f32 4 成分/画素 | premultiplied |

Direct2D が YMM4 プロセッサへ渡す形式（`B8G8R8A8_UNorm` /
`R32G32B32A32_Float`、ともに premultiplied）に合わせた。コアは straight α の
f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため 0 になる
（コアは色を premultiplied のままアルファと一緒に平滑化するので、隠れた色が
可視画素へ混ざることはない）。float 形式では HDR 値を切り捨てない。
出力 α は入力 α のまま（形は変わらない）。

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
同時に複数呼んでもよい。コア内部の並列化はスレッド数によらずビット同一の
結果を返す（コアのテストで確認済み）。panic は境界で捕捉し、C ABI の外へは出さない。

## ビルドと検証

```sh
cargo test --release -p l0_gradient_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p l0_gradient_ffi
# → target/x86_64-pc-windows-msvc/release/l0_gradient_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
3 ケース＝default_twist / equal_lambdas / green_only_scaled）で ABI 出力が
コアの `effect::render` とビット単位で一致すること、BGRA8 の往復
（恒等＝λ 全部 0、float 経路との一致）、α=1/2 での premultiplied 往復
（比較対象はコア出力の premultiplied 化）、既定値補完（NULL・短い配列・
余分な値）とエラーコードを検証する。ソルバーが全体依存なのでフィクスチャは
パリティと同じ原寸で回す（1 ケース数秒かかる）。
