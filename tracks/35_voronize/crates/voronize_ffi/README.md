# voronize_ffi — Voronize の C ABI（AE 以外のホスト向け）

`voronize_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/35_voronize/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_voronize_param_count(void);
int32_t  onmk_voronize_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_voronize_param_count` — パラメーターの **f64 スロット数（26）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_voronize_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
AE 版は 25 パラメーターを持つが、そのうち Map Layer（#9）はレイヤー参照で
スカラー値ではないため**スロットを持たない**。この ABI では密度マップは常に
フレーム自身になる（下記）。残り 24 個のうち Edge Color が R, G, B の
3 スロットに展開されるため、合計 26 スロットになる：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Cell Size | 1〜2000 px（AE スライダーは 1〜120） | 24 |
| 1 | Independent Width/Height | 0 / 1（チェックボックス） | 0 |
| 2 | Cell Width | 1〜2000 px（AE スライダーは 1〜120） | 24 |
| 3 | Cell Height | 1〜2000 px（AE スライダーは 1〜120） | 24 |
| 4 | Jitter | 0〜100（%） | 100 |
| 5 | Seed | 0〜10000（整数） | 1 |
| 6 | Sample Mode | ポップアップ（1=Center / 2=Approx Average） | 1 |
| 7 | Density Mode | ポップアップ（1=Uniform / 2=Luminance / 3=Saturation / 4=Hue / 5=Edge Detect） | 1 |
| 8 | Invert Map | 0 / 1（チェックボックス） | 0 |
| 9 | Map Black Point | 0〜100（%） | 0 |
| 10 | Map White Point | 0〜100（%） | 100 |
| 11 | Map Gamma | 0.10〜9.99 | 1 |
| 12 | Density Strength | 0〜100（%） | 100 |
| 13 | Min Density | 0〜100（%） | 10 |
| 14 | Edge Detect Gain | 0〜200（AE スライダーは 0〜40） | 10 |
| 15 | Show Outline | 0 / 1（チェックボックス） | 1 |
| 16 | Edge Width | 0〜400 px（AE スライダーは 0〜8） | 0 |
| 17〜19 | Edge Color | R, G, B（各 0〜1） | 0, 0, 0（黒） |
| 20 | Edge Opacity | 0〜100（%） | 100 |
| 21 | Hard Edge | 0 / 1（チェックボックス） | 0 |
| 22 | Output Mode | ポップアップ（1=Image / 2=Borders / 3=Distance / 4=Seeds） | 1 |
| 23 | Amount | 0〜100（%） | 100 |
| 24 | Corner Smooth | 0〜100（%） | 50 |
| 25 | Crop to Source Bounds | 0 / 1（チェックボックス） | 0 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- % のスロットは AE 境界と同じく f64 で 100 で割り f32 に狭める。既定値も
  AE 登録式（f32 の割合 × 100.0 を f32 で計算してから widen）で組み立てるため、
  Min Density の既定はちょうど 10 になる（f32 の 0.1 を f64 化した値を
  100 倍した 10.000000149… ではない）。
- Seed は AE 境界では整数スライダー。この ABI では f64 で受け、0 方向へ
  切り捨ててから 0〜10000 にクランプする（整数で渡せば AE と同一になる）。
  ポップアップは 0 方向へ切り捨ててからコア自身の `from_popup` に通す
  （範囲外は既定値に落ちる）。チェックボックスは 0 以外で on。
- Crop to Source Bounds は全体レイヤーレンダリングモデルでは原典でも
  no-op（出力バッファのトリミングのみのコア外の概念）で、コアは値を
  読まない。スロットはパラメーター順の忠実さのためにだけ存在する。
- AE 境界にある解像度ダウンスケール係数（`ds`）はこの ABI には無い。
  AE 版では Cell Size / Cell Width / Cell Height / Edge Width が `ds` 倍
  されるが、ホストはフルフレームを渡すため無倍率（AE の `ds = 1` 相当）で
  効く。AE のプレビュー（低解像度で `ds > 1`）とはセルの効きが違うが、
  AE のフル解像度レンダーとは一致する。
- **Map Layer は無い**: 密度マップは常に処理対象のフレーム自身。
  これは AE 版で Map Layer を未設定にしたときの挙動そのもので、
  AE 版のレガシー Render 経路（レイヤーチェックアウトが無い）も同じ
  フォールバックを取る。別レイヤーをマップに使う見た目はこの ABI では
  表現できない（ABI 拡張が別途必要）。
- **格子のアンカーと母集団**: 格子はフレーム中心にアンカーされ、密度解析の
  自動ストレッチ（フレーム全体の min/max）・散布・Corner Smooth はすべて
  フレーム全体で決まる。AE 版はレイヤー全体が母集団だが、こちらでは
  アイテムのフレームが母集団になるため、アイテムがレイヤーの一部だけを
  占める場合はセルの位相と密度の効きが AE と変わり得る。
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
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため
0 になるが、コア自身も入力を premultiplied 化してから処理するため
（サンプリングも密度解析も premultiplied バッファに対して行い、α=0 の色は
入口で 0 になる）、隠れた色が可視画素へ混ざることは AE 版でも無い。
出力 α はコアが決める：Image モードでは各画素が自セルのサンプル画素の
α を取り（フレーム外のサイトは透明をサンプルする）、診断表示
（Borders / Distance / Seeds）は α=1 を書く。float 形式では HDR 値を
切り捨てない。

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
cargo test --release -p voronize_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p voronize_ffi
# → target/x86_64-pc-windows-msvc/release/voronize_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
19 ケース＝全て自己マップ経路。aexlo でも Map Layer は設定できない）で
ABI 出力がコアの `effect::render` とビット単位で一致すること
（比較は premultiplied 空間）、BGRA8 の往復（Amount 0 = 恒等パラメーターでの
バイト完全一致・float 経路との一致）、α=1/2 での premultiplied 往復
（Voronize の出力 α はサンプル画素由来のため、比較対象は入力ではなく
コア出力の premultiplied 化）、既定値補完（NULL・短い配列・余分な値）と
エラーコードを検証する。
