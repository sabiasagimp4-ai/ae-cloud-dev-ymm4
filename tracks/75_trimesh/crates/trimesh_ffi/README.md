# trimesh_ffi — Sa_trimesh の C ABI（AE 以外のホスト向け）

`trimesh_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/75_trimesh/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_trimesh_param_count(void);
int32_t  onmk_trimesh_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_trimesh_param_count` — パラメーターの **f64 スロット数（14）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_trimesh_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
色（Wire Color）は R, G, B の 3 スロットに展開するので、
AE パラメーター 12 個 = f64 スロット 14 個：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Triangle Count | 4〜30000（スライダー 4〜8000） | 2000 |
| 1 | Detail | 0〜10（スライダー 0〜4、0 は均一配置） | 1.0 |
| 2 | Edge Importance | 0〜1000 %（スライダー 0〜200） | 100 |
| 3 | Luminance Importance | 0〜1000 %（スライダー 0〜200） | 50 |
| 4 | Color Importance | 0〜1000 %（スライダー 0〜200） | 50 |
| 5 | Uniform | 0〜100 % | 15 |
| 6 | Random | 0〜100 % | 0 |
| 7 | Color Space | ポップアップ（1=RGB / 2=OKLab） | 1 |
| 8 | Output | ポップアップ（1=Flat / 2=Wireframe / 3=Flat + Wireframe） | 1 |
| 9–11 | Wire Color (R, G, B) | 各 0〜1 | (0, 0, 0) |
| 12 | Random Seed | 0〜9999（スライダー 0〜100） | 0 |
| 13 | Amount | 0〜100（%） | 100 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- コアは f64 通しで、浮動小数点の既定値（1.0 / 100 / 50 / 50 / 15 / 0 / 100）は
  すべて f32 で正確に表せるため、AE ホストの f32 `dephault` 拡幅は本トラックでは
  何も変えない（Track 67 の既定値トラップは発火しない。プレビューも同じ
  `host_default` モデリングを通している）。
- Triangle Count / Random Seed は AE 境界では整数スライダー。この ABI では f64 で
  受け、0 方向へ切り捨ててから有効範囲にクランプする（整数で渡せば AE と同一になる）。
  Random Seed のクランプはホスト側の規則（コアの `Settings::sanitized` は
  シードをクランプしない）なので、この層で AE 境界に合わせて行う。
- Importance 類は表示 % を有効範囲（0〜1000）にクランプしてから 100 で割り、
  Uniform / Random / Amount は 0〜100 % を 100 で割る。AE 境界
  （プレビューの変換）と同順序。
- 範囲外・非有限の値はコア側の `Settings::sanitized` が AE 境界と同じ規則で処理する。
- **解析スケール（ascale）**: メッシュの粗さはレイヤー寸法と Triangle Count から
  決まる解析スケールに依存する。AE 版はこれを PreRender でレイヤー寸法から
  計算して渡す。この ABI はフレーム全体専用で、フレームがそのままレイヤーに
  相当するため、同じ式（`analysis_scale`）をフレーム寸法で計算する。
  パラメーター自体にダウンスケール係数（`ds`）で拡縮されるものは AE 版にも
  無い（解像度は寸法そのものとして入る）ため、YMM4 のフルフレーム描画は
  AE のフルフレーム描画とビット一致する。
- **メッシュの位相**: メッシュは全体構造で、候補点はレイヤー座標の格子から
  決まる。AE 版はレイヤー全体をチェックアウトして常にレイヤー原点で組む。
  この ABI もフレーム全体を渡される前提でフレーム左上を原点に組むため、
  フルフレームでは一致するが、AE でレイヤーをトリミングした状態とは
  位相が一致しない場合がある。YMM4 ではアイテムのフレームが原点になる。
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
Trimesh は入力を premultiplied の平面に復号してから三角形ごとに平均する
（コア内部の処理）ため、透明画素の隠れた色は premultiplied の重み（0）として
しか効かず、可視画素へ混ざることはない。
出力 α はエフェクト自身が計算する（入力 α の三角形平均。ワイヤーはそれを
引く三角形のカバレッジを取る）ため、Wireframe 出力では線でない画素が
透明になり、不透明な入力でも出力 α が 1 未満になる。float 形式では
HDR 値を切り捨てない。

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
cargo test --release -p trimesh_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p trimesh_ffi
# → target/x86_64-pc-windows-msvc/release/trimesh_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
13 ケース）で ABI 出力がコアの `effect::render` とビット単位で一致すること
（比較は premultiplied 空間）、BGRA8 の往復（Amount 0 = 恒等パラメーターでの
バイト完全一致・float 経路との一致。後者は Wireframe の α<1 ケースでも確認）、
α=1/2 での premultiplied 往復（Trimesh の出力 α はエフェクト自身が計算するため、
比較対象は入力ではなくコア出力の premultiplied 化）、既定値補完
（NULL・短い配列・余分な値）とエラーコードを検証する。
