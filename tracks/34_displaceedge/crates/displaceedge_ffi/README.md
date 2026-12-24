# displaceedge_ffi — DisplaceEdge の C ABI（AE 以外のホスト向け）

`displaceedge_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/34_displaceedge/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲し、Track 47 の
`glitchchroma_ffi` と同じく末尾にフレーム番号のスロットを 1 つ追加している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_displaceedge_param_count(void);
int32_t  onmk_displaceedge_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_displaceedge_param_count` — パラメーターの **f64 スロット数（21）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_displaceedge_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
色・ポイントのパラメーターは無いので展開はなく、AE パラメーター 20 個に
対して f64 スロット 20 個、加えて AE パラメーターではないフレーム番号の
スロットが末尾に 1 つ：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Detection Scale | 0〜32（px） | 1.5 |
| 1 | Threshold | 0〜255（整数スライダー） | 40 |
| 2 | Contrast | 0.01〜16 | 1 |
| 3 | Radius | 0〜512（px） | 48 |
| 4 | Strength | 0〜2000（px） | 46 |
| 5 | Turbulence | 0〜100（%、コアは割合で保持） | 60.00000238418579 |
| 6 | Turbulence Detail | 1〜8（整数スライダー） | 4 |
| 7 | Swirl Size | 8〜4000（px） | 220 |
| 8 | Flow Speed | 0〜10000（%、コアは倍率で保持） | 100 |
| 9 | Dispersion | 0〜3200（%、コアは割合で保持） | 34.99999940395355 |
| 10 | Dispersion Steps | 3〜128（整数スライダー） | 16 |
| 11 | Warp Red | −800〜800（%、コアは割合で保持） | 50 |
| 12 | Warp Blue | −800〜800（%、コアは割合で保持） | 100 |
| 13 | Warp Rotation | −180〜180（度） | 0 |
| 14 | Iridescence | 0〜100（%、コアは割合で保持） | 55.000001192092896 |
| 15 | Light Angle | −180〜180（度） | 55 |
| 16 | Seed | −4096〜4096（整数スライダー） | 0 |
| 17 | Phase | −10000〜10000（整数スライダー） | 0 |
| 18 | Output | 1=Composite / 2=Flow Direction / 3=Strength Mask | 1 |
| 19 | Sampling Quality | 1=Standard / 2=Fast | 1 |
| 20 | **Frame**（AE パラメーターではない追加スロット） | フレーム番号 | 0 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 変換は AE 境界（`displaceedge_plugin::settings()`）と同一：浮動小数点スライダーは
  f64 で有効範囲にクランプしてから f32 へ狭める（巨大な有限値を先に狭めると
  無限大になり既定値へ落ちてしまうため、順序が効く）。% 系（Turbulence /
  Flow Speed / Dispersion / Warp Red / Warp Blue / Iridescence）は f64 で 100 で割り
  割合の範囲にクランプしてから f32 へ狭める。整数スライダーは 0 方向へ切り捨てて
  から AE 境界と同じ範囲にクランプする（端数を持つ値は補間するホストからしか
  来ない）。ポップアップはコア自身の `from_popup` を通す。非有限値は NaN のまま
  残り、コアの `Settings::sanitized` が既定値へ落とす。
- % 系の既定スロット 3 つ（Turbulence / Dispersion / Iridescence）は、コアの
  f32 割合を AE の登録式（`fraction as f64 * 100.0`）で広げた値をそのまま
  運ぶため、見かけ上端数を持つ（Track 67 の f32 広げ）。境界変換で割り戻すと
  コアの既定値に正確に戻る。他の既定値は f32 でも f64 でも正確。
- **フレームスロット**：コアの唯一の時間依存はフレーム番号で、
  `animTime = frame × FlowSpeed + Phase` と解析的に合成される（過去フレームの
  画素は読まない）。AE 版がレイヤー時刻から切り捨てで得るフレーム番号を、
  ホストはアイテム内フレーム番号としてこのスロットに渡す。端数は四捨五入、
  非有限値は 0 に落とす。Flow Speed が 0 のときフレーム番号は出力に影響しない。
- **ダウンスケール係数 `ds` の差は無い**：全ての距離は AE 境界でもホストの
  ダウンスケールで拡縮されない（レンダリング画素が定義）。ABI に `ds` が
  無くても失うものはなく、同じ画素に対しては AE のフル解像度レンダーと
  ビット一致する。ただし母集団は違う：AE はレイヤー全体をレンダーして
  切り出すが、この ABI は渡されたフレーム全体が母集団になる（エッジ場は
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

**隠れた色（premultiplied がコアの内部形式そのもの）**：このコアはサンプリングを
全て内部で premultiplied 化したフレームから行う。エッジ検出の Scharr タップは
premultiplied 色を双線形で引き、タップごとに `a > 0 ? c / a : 0` のシェーダ式
ガードで戻し、分光スイープも反射境界の premultiplied サンプルを同じガードで
戻す。つまり α=0 の画素の隠れた色は、AE 版でもサンプリング前に α が掛かって
消えるため、何にも寄与しない。premultiplied から復元できない色はコア自身も
使わない色であり、この ABI で失うものはない（promist 型のような「隠れた色が
効く」コアとは対照的）。α>0 の画素は正確に復元される。出力 α は Composite では
中心画素の α の素通し（α は決して動かない）、デバッグ表示（Flow / Mask）では
シェーダと同じく 1 を書く。float 形式では HDR 値を切り捨てない。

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

ラッパーは無状態で、コアは (画像, パラメーター, フレーム) の純粋関数。
どのスレッドからでも、同時に複数呼んでもよい。panic は境界で捕捉し、
C ABI の外へは出さない。

## ビルドと検証

```sh
cargo test --release -p displaceedge_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p displaceedge_ffi
# → target/x86_64-pc-windows-msvc/release/displaceedge_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML の
全 10 ケース＝default / steps3 / fast_quality / flow_mode / mask_mode /
no_turbulence_no_glint / identity / phase_seed / big_warp_rotation /
fine_detail、いずれもフレーム 0）で ABI 出力がコアの `effect::render` と
ビット単位で一致すること、BGRA8 の往復（恒等パラメーター集合＝Dispersion 0 +
Iridescence 0 でのバイト完全一致・float 経路との一致）、α=1/2 での
premultiplied 往復（比較対象はコア出力の premultiplied 化）、フレーム
スロットが animTime を駆動すること（フレーム 0/30 がコアの各フレームの
レンダーと一致し、Flow Speed 0 ではフレームが無力）、既定値補完
（NULL・短い配列・余分な値）とエラーコードを検証する。
