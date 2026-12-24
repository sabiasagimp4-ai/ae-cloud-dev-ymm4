# vector_warp_ffi — Vector Warp の C ABI（AE 以外のホスト向け）

`vector_warp_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル。量子化・領域分割・輪郭追跡・パンク膨張・シェイプ演算子・描き戻しの
サブモジュール群も含む）を、小さく安定した C ABI で包んだ cdylib。
最初の消費者は `tracks/06_vector_warp/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_vector_warp_param_count(void);
int32_t  onmk_vector_warp_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_vector_warp_param_count` — パラメーターの **f64 スロット数（63）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_vector_warp_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
色パラメーター（Outline Color）は R, G, B の 3 スロットに展開する
（AE パラメーターは 61 個、f64 スロットは 63 個）。ポップアップは AE の
1 始まりの値をそのまま渡す。Repeater Center / Twist Center は AE でも
X・Y 別々のスライダーなので、そのまま 1 スロットずつ対応する。

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Posterize Levels | 1〜256（整数） | 8 |
| 1 | Smoothness | 0〜100 px（スライダー 0〜10） | 1.5 |
| 2 | Min Region | 0〜1000 px（スライダー 0〜50） | 4 |
| 3 | Pucker & Bloat | −100〜100 % | 0 |
| 4 | Decimate | 0〜100 % | 0 |
| 5 | Path Type | ポップアップ（1=Smooth / 2=Polygon） | 1 |
| 6 | Outline Width | 0〜100 px（スライダー 0〜20） | 0 |
| 7〜9 | Outline Color | R, G, B（各 0〜1） | 0, 0, 0 |
| 10 | View | ポップアップ（1=Result / 2=Paths / 3=Overlay） | 1 |
| 11 | Level | 0〜100 % | 100 |
| 12 | Gap Fill | ポップアップ（1=Pre-warp Colour / 2=Transparent） | 1 |
| 13 | Merge Paths | ポップアップ（1=Off / 2=Add / 3=Subtract / 4=Intersect / 5=Exclude Intersections） | 1 |
| 14 | Trim Start | 0〜100 % | 0 |
| 15 | Trim End | 0〜100 % | 100 |
| 16 | Trim Offset | −3600〜3600（スライダー −360〜360） | 0 |
| 17 | Trim Multiple Paths | ポップアップ（1=Simultaneously / 2=Individually） | 1 |
| 18 | Offset Amount | −100〜100 px（スライダー −50〜50） | 0 |
| 19 | Offset Line Join | ポップアップ（1=Miter / 2=Round / 3=Bevel） | 1 |
| 20 | Offset Miter Limit | 1〜20（スライダー 1〜10） | 4 |
| 21 | Repeater Copies | 1〜50（整数） | 1 |
| 22 | Repeater Offset | −50〜50（整数） | 0 |
| 23 | Repeater Center X | −1000〜2000 %（スライダー 0〜100） | 50 |
| 24 | Repeater Center Y | −1000〜2000 %（スライダー 0〜100） | 50 |
| 25 | Repeater Position X | −4000〜4000 px（スライダー −200〜200） | 0 |
| 26 | Repeater Position Y | −4000〜4000 px（スライダー −200〜200） | 0 |
| 27 | Repeater Scale | 1〜1000 %（スライダー 50〜200） | 100 |
| 28 | Repeater Rotation | −3600〜3600（スライダー −360〜360） | 0 |
| 29 | Repeater Start Opacity | 0〜100 % | 100 |
| 30 | Repeater End Opacity | 0〜100 % | 100 |
| 31 | Repeater Composite | ポップアップ（1=Below / 2=Above） | 2 |
| 32 | Round Corners Radius | 0〜500 px（スライダー 0〜100） | 0 |
| 33 | Twist Angle | −3600〜3600（スライダー −360〜360） | 0 |
| 34 | Twist Center X | −1000〜2000 %（スライダー 0〜100） | 50 |
| 35 | Twist Center Y | −1000〜2000 %（スライダー 0〜100） | 50 |
| 36 | Wiggle Size | 0〜500 px（スライダー 0〜50） | 0 |
| 37 | Wiggle Detail | 0〜20（整数） | 2 |
| 38 | Wiggle Points | ポップアップ（1=Corner / 2=Smooth） | 2 |
| 39 | Wiggle Correlation | 0〜100 % | 50 |
| 40 | Wiggle Temporal Phase | −100000〜100000（スライダー −360〜360） | 0 |
| 41 | Wiggle Spatial Phase | −100000〜100000（スライダー −360〜360） | 0 |
| 42 | Wiggle Seed | 0〜10000（整数） | 0 |
| 43 | Zig Zag Size | 0〜500 px（スライダー 0〜50） | 0 |
| 44 | Zig Zag Ridges | 1〜50（整数） | 4 |
| 45 | Zig Zag Points | ポップアップ（1=Corner / 2=Smooth） | 1 |
| 46 | Min Width | 0〜20 px（スライダー 0〜10） | 3 |
| 47 | Denoise | 0〜8 px | 4 |
| 48 | Keep Lines | 0〜100 %（スライダー 0〜50） | 15 |
| 49 | Edge Smoothing | 0〜3 px | 1.5 |
| 50 | Gradient Fill | 0〜100 % | 100 |
| 51 | Edge Snap | 0〜3 px | 0 |
| 52 | Size Scaling | ポップアップ（1=Scale to Layer Size / 2=Fixed Pixels） | 1 |
| 53 | Turbulence | 0〜2000 px（スライダー 0〜300） | 0 |
| 54 | Turbulence Size | 1〜4000 px（スライダー 20〜1000） | 250 |
| 55 | Turbulence Complexity | 1〜6（整数） | 3 |
| 56 | Turbulence Evolution | −100000〜100000（スライダー −360〜360） | 0 |
| 57 | Polar Warp | 0〜100 % | 0 |
| 58 | Polar Angle | 0〜1440（スライダー 0〜720） | 360 |
| 59 | Polar Share | 0〜100 % | 100 |
| 60 | Polar Seed | 0〜10000（整数） | 0 |
| 61 | Polar Center Spread | 0〜1000 %（スライダー 0〜400） | 0 |
| 62 | Centroid Scale | 0〜300 %（スライダー 50〜200） | 100 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 既定値はコアの `Settings::default()` から組み立てる（手書きの写しではない）。
  AE の float スライダー既定値はプラグイン側でも f32 の値を f64 に広げて登録して
  いるため、この ABI の既定値（f32 フィールドを `as f64` したもの）と一致する。
- 変換は AE 境界（プラグインの `settings()` と、それに合わせて書かれたプレビューの
  `parse_settings`）と同じ：float は有効範囲にクランプして f32 化、整数スライダーは
  四捨五入してからクランプ、ポップアップはコア自身の `from_popup` を通す。
  コアに `sanitized()` は無く、非有限値の処理はコア内部の `finite_or` が担う。
- AE 境界にある解像度ダウンスケール係数（`ds`）はこの ABI には無い。
  AE 版はピクセル系の設定を `ds` で拡縮するが、ホストはフルフレームを渡すため
  無倍率（AE の `ds = 1` 相当）で効く。

## 形式とステータス

| 形式 | 意味 |
|---|---|
| 0 | BGRA8、premultiplied alpha、4 バイト/ピクセル（Direct2D の `B8G8R8A8_UNorm`） |
| 1 | RGBA32F、premultiplied alpha、16 バイト/ピクセル（`R32G32B32A32_Float`） |

| 戻り値 | 意味 |
|---|---|
| 0 | 成功 |
| −1 | 入力または出力ポインターが NULL |
| −2 | 幅・高さが範囲外（1〜32768） |
| −3 | 形式が不明 |
| −4 | ストライド不足（または float 形式で 4 の倍数でない） |
| −100 | エフェクトが panic した（出力の内容は不定） |

- ストライドはバイト単位。行サイズより大きくてよい（余りは読み飛ばす／書かない）。
- 入力と出力に同じバッファを渡してよい（入力は全量デコードしてから出力する）。
- 状態を持たない純関数なので、複数スレッドから同時に呼んでよい。

## アルファの扱い

- コアはアルファを二値として扱う（0.5 以上が不透明）。premultiplied 入力の
  隠れ色は復元できないが、コアは隠れ色を一切参照しないため、見た目に影響しない。
- 出力アルファはコア自身が決める（領域の重なり＋アンチエイリアスされた縁）。
  premultiplied 形式で出すため、直値との比較は premultiplied 化したコア出力と行う
  （テストで確認済み）。

## テスト

`cargo test --release -p vector_warp_ffi`

- パリティフィクスチャ（testdata/test01・test02、`scripts/cloud/parity/vectorwarp.toml`
  と同じ 3 ケース＝既定 / Centroid Scale 130 / 70）で、float 経路の出力が
  `effect::render` とビット一致（タイト＋パディング付きストライド、premultiplied 空間で比較）。
  TOML の届かないシェイプ演算子・View のケースも test01 で追加してある。
- BGRA8：Level 0（恒等パラメーター）でバイト往復が完全一致／float 経路と不透明入力で一致。
- α=1/2 の premultiplied 往復が premultiplied 化したコア出力とビット一致。
- 既定値（NULL＝全既定／短い配列／余分な値）とエラーコード 4 種。
- `effect.rs` 自身のユニットテストもこのクレートのテストに含まれる。
