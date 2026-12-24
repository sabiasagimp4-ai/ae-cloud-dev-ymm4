# coolblur_ffi — CoolBlur の C ABI（AE 以外のホスト向け）

`coolblur_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/36_coolblur/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_coolblur_param_count(void);
int32_t  onmk_coolblur_gpu_status(void);
int32_t  onmk_coolblur_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_coolblur_param_count` — パラメーターの **f64 スロット数（30）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_coolblur_gpu_status` — GPU モードの状態照会（追加エクスポート。
  既存ホストは呼ばなくてよい）。下記「GPU モード」参照。
- `onmk_coolblur_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
ポイントは X, Y の 2 スロット（フレーム画素座標）に、色は R, G, B の
3 スロットに展開する。AE パラメーター 24 個のうち Depth Layer
（レイヤーパラメーター）はスロットを持たないため、30 スロットになる：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Focus Mode（ポップアップ） | 1=Linear / 2=Radial / 3=Depth Map / 4=Uniform | 1 |
| 1 | Focus Center X（フレーム px） | — | フレーム幅 / 2 |
| 2 | Focus Center Y（フレーム px） | — | フレーム高さ / 2 |
| 3 | Focus Width | 0〜4000 | 200 |
| 4 | Feather | 0〜2000 | 300 |
| 5 | Angle（度、16.16 固定小数点にスナップ） | — | 0 |
| 6 | Invert（チェックボックス） | 0 / 1 | 0 |
| — | Depth Layer（レイヤー） | **スロットなし** | — |
| 7 | Focus Distance | 0〜1 | 0.5 |
| 8 | Focus Range | 0〜1 | 0.1（f32 広げ値 0.10000000149011612） |
| 9 | Depth Feather | 0〜1 | 0.2（f32 広げ値 0.20000000298023224） |
| 10 | Max Radius | 0〜400（AE スライダーは 0〜100） | 20 |
| 11 | Bokeh Edge（%） | −100〜100 | 0 |
| 12 | Highlight Boost（%） | 0〜100 | 30（f32 で ×100 した登録値） |
| 13 | Highlight Threshold | 0.05〜1 | 0.8（f32 広げ値 0.80000001192092896） |
| 14 | Bokeh Emphasis（%） | 0〜200 | 0 |
| 15 | Dispersion（スライダー値、内部 ×0.003） | −1000〜1000 | 25 |
| 16 | Anamorphic Ratio | 0.5〜2 | 1 |
| 17 | Show Focus Map（チェックボックス） | 0 / 1 | 0 |
| 18 | Quality（ポップアップ） | 1=Fast / 2=Balanced / 3=High | 2 |
| 19〜21 | Disperse Color 1 (Inner) R, G, B | 0〜1 | 1, 0, 0 |
| 22〜24 | Disperse Color 2 (Mid) R, G, B | 0〜1 | 0, 1, 0 |
| 25〜27 | Disperse Color 3 (Outer) R, G, B | 0〜1 | 0, 0, 1 |
| 28 | Edge Repeat（チェックボックス） | 0 / 1 | 1 |
| 29 | Linear Light（チェックボックス） | 0 / 1 | 1 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 変換は AE 境界（`coolblur_plugin::settings()`、プレビューの `parse_settings`）
  と同一：浮動小数点スライダーは f64 で有効範囲にクランプしてから f32 へ狭める。
  % 系（Bokeh Edge / Highlight Boost / Bokeh Emphasis）は f64 で 100 で割って
  から狭める（コアは割合で保持する）。Dispersion は狭めてから f32 で
  `DISPERSION_SCALE`（0.003）を掛ける（プラグインの順序）。ポップアップは
  コア自身の `from_popup` を通り、チェックボックスは非ゼロで真。
- **Angle は AE の 16.16 固定小数点グリッドにスナップする**（`sa_inshou_ffi`
  と同じ）：AE は角度パラメーターを 16.16 固定小数点で保持するため、
  プラグインが読み戻す値は 1/65536 グリッド上にあり、スロット値も同じ
  グリッドへ寄せて初めて AE と同じコア値になる（例：30.05 →
  30.0500030517578125）。
- 既定値の一部は f32 を f64 へ広げた値（Focus Range / Depth Feather /
  Highlight Threshold）：AE ホストの `PF_FloatSliderDef.dephault` が f32 で
  あるため（Track 67 の host_default）、ホストが報告する既定はこの広げ値で、
  境界で狭めるとコアの f32 既定へ正確に戻る。テストでリテラルを固定している。
  Focus Center の既定は AE のポイント既定（50 %, 50 %）を処理中フレームの
  画素座標へ実体化したもの（プレビューが画像中央で置き換えるのと同じ）。
- **Depth Layer は運べない**：レイヤーパラメーター（第 2 の画像）はこの ABI の
  対象外。Focus Mode = Depth Map のときは、AE 版で Depth Layer 未設定の
  ときと全く同じ描画になる（深度なし＝全面シャープ。コアの設計済み
  フォールバックで、プラグインのレガシー Render 経路も同じ
  `effect::render` 入口を使う）。Focus Distance / Focus Range /
  Depth Feather のスロットはその場合使われないだけで、順序は AE と揃えてある。
- **ダウンスケール係数 `ds`**：AE 版は Focus Width / Feather / Max Radius を
  読み取り時に `ds` 倍する。ABI に `ds` は無く、値は無倍率で効く
  （AE のフル解像度レンダー＝ `ds = 1` と一致）。Focus Center は AE でも
  レイヤー座標のまま（拡縮されない）。
- このコアには `Settings::sanitized` が無い（AE ホストが有効範囲を強制する
  ためプラグイン側に不要）。AE ホストからは届き得ない非有限値のスロットは、
  この層でそのスロットの既定値へ落とす。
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

**コアは premultiplied ネイティブ（halation 型であって promist 型ではない）**：
コアの最初の段は入力を straight → premultiplied へ変換し、全てのタップは
被覆率込みの値だけを読む。したがって α=0 の画素の隠れた色は、AE 版でも
（変換段で被覆率 0 が掛かり）何にも寄与しない。premultiplied から隠れた色が
復元できず 0 になることは見た目に影響しない。出力側も、コアの
`to_straight` は α≤1e-6 の画素の色を 0 にするため、premultiplied 表現では
一致する。出力アルファはコア自身が決める（入力アルファを中間タップ半径で
ぼかしたもの）ため、往復テストの比較対象は入力 α ではなく
premult（コア出力）。float 形式では HDR 値を切り捨てない。

**母集団の違い**：AE 版はレイヤー全体をレンダーして部分範囲を切り出す。
この ABI は渡されたフレーム全体が母集団になる（フォーカスマップ・FFT の
畳み込み・玉ボケ強調の全てがフレーム基準）。同じ画素を渡せば、CPU 経路の
出力は `effect::render` とビット単位で一致する（GPU モードが発動する
構成では下記の許容誤差の範囲で一致する）。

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
cargo test --release -p coolblur_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p coolblur_ffi
# → target/x86_64-pc-windows-msvc/release/coolblur_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
9 ケース＝default / radial / uniform_fft_r60 / gather_small_dispersion /
dispersion_anamorphic_edge / emphasis / show_map /
quality_high_no_edge_no_linear / invert_angled_band）で ABI 出力が
コアの `effect::render` とビット単位で一致すること（比較は premultiplied
形式：コアは出力アルファを自分で計算するため、不透明フィクスチャでも
FFT ビン合成のアルファが 1 から 1 ulp ずれることがあり、straight 比較では
見かけの色差になる。FFI のエンコードは同じ straight 値に同じアルファを
掛けるので、premultiplied 比較が正確な形）、BGRA8 の往復
（恒等集合＝ Max Radius 0 ＋ Linear Light off。Max Radius 0 だけでは
Linear Light の往復がビット一致しないため恒等にならない）、α=1/2 での
premultiplied 往復（比較対象はコア出力の premultiplied 化）、既定値補完
（NULL・短い配列・余分な値・非有限値）とエラーコードを検証する。
GPU テストが 4 件ある：GPU↔CPU 許容テスト（フィクスチャ寸法）、
1080p 実測テスト（`#[ignore]`、明示実行時のみ）、フィクスチャ寸法が
振り分け閾値ちょうどで CPU に落ちてビット一致することの固定、
ビン境界の閉形式がコアの走査の逐語転写と一致することの固定。
フィクスチャ寸法（480×270）は自動振り分けの閾値以下なので、従来テストは
GPU の有無によらず CPU で決定的に走る（ただしハードウェア GPU のある
機械では、実アダプタが拾われれば `onmk_coolblur_gpu_status` が 1 を返す
ようになる。フィクスチャのビット一致テスト自体は寸法で CPU に固定
されるため影響を受けない）。

## GPU モード

ユーザーの決定（2026-11-28：「近似などを用いて。1%くらいの誤差は
許容」）を受けて、層状 FFT ぼかしエンジンに wgpu コンピュート版を
追加した（`src/gpu.rs`、Track 82 の GPU モードと同型）。CoolBlur の
AE 時代の原典は GPU 実装であり、CPU の FFT 移植が迂回路だった。
本節が GPU モードの正。

- **既定では使わない**：RTX 3060 の実測（1080p・既定値）で GPU は約 1,030 ms、
  CPU の FFT エンジンは約 200 ms だった。このため GPU は環境変数
  `ONMK_COOLBLUR_GPU` を設定したときだけ使う。
- **置き場所**：GPU 実装はこのクレートの中だけにある。AE プラグインは
  リンクしないため、AE パリティは従来どおり CPU 経路で bit-identical
  （18/18。初回実行では emphasis / test01 の aexlo レンダーが混雑下で
  既定の 300 秒タイムアウトに触れて 17/18 比較＋1 件タイムアウト、
  再実行で全件 identical を確認。タイムアウトは描画の正しさではなく
  この VM の混雑によるもので、対の emphasis / test02 は 290.9 秒で
  identical だった）。
- **式の同一性**：段構成はコアと同一（premultiplied 化 → Linear Light
  変換 → ハイライトブースト → ビン別ディスクカーネルの FFT 畳み込み
  → 焦点マップ量での合成 → ブースト解除 → 逆変換 → straight 化）。
  ビン境界・タップのブラケット・カーネル形状（楕円ディスク＋
  アンチエイリアス縁）・正規化・合成重みはコアから写したもので、
  再発明はしていない。値が変わらない範囲の相違は 2 点だけ：
  (1) 変換サイズがコアの 5-smooth 数ではなく 2 の冪（切り捨て後の
  円畳み込みはパディングがカーネル支持を超えるため一致する）、
  (2) スペクトルを半分ではなく全量保持する（保存形式の最適化で
  あって数学ではない）。ホスト側の準備計算（ビン・ブラケット・
  重み・カーネル）はコアと同じ f32 演算でミラーし、FFT 本体は
  radix-2 で f32 複素演算。フォーカスマップ（Linear / Radial /
  Uniform）もシェーダ内でコアの式どおりに作る。
- **発動条件**（全て満たすときだけ）：
  - フレームが 480×270 px **超**（フィクスチャ寸法は CPU に固定され、
    従来テストは決定的に CPU で走る）。
  - 遅延初期化で得たアダプタが **非 CPU**（ハードウェア）。ソフト
    ウェアアダプタ（llvmpipe 等）は初期化できるが自動振り分けは
    CPU に固定される。
  - 実装済み構成であること：Show Focus Map オフ、Focus Mode が
    Depth Map でない（この ABI は深度を持たず、コアの全面シャープ
    フォールバックは CPU で正確かつ無償）、Bokeh Emphasis が 0
    （強調層は Vogel ギャザーで v1 の対象外）、実効半径が 8 以上
    （未満はコアのギャザーエンジン経路）。
  - 環境変数 `ONMK_COOLBLUR_NO_GPU` が未設定で、過去に GPU 失敗が
    無いこと。
- **失敗時の振る舞い**：初期化失敗・アダプタ喪失・デバイスロスト・
  シェーダ異常は全て不可視に CPU コアへ落ち、そのプロセスは以後
  CPU に固定される。デバイスロストが描画中に起きた場合は、その
  フレーム自体を CPU で描き直す。ホストから見た ABI・ステータス
  コードに変化は無い。
- **状態照会**：追加エクスポート `onmk_coolblur_gpu_status()` が
  プロセスの GPU 状態を返す（ABI 版は 1 のまま、既存ホストは
  呼ばなくてよい）。0 = CPU のみ（アダプタ無し・初期化失敗・
  デバイスロスト後）、1 = ハードウェアアダプタで GPU 準備完了
  （上記条件を満たす描画が GPU に乗る）、2 = ソフトウェア
  アダプタで準備完了（エンジンは動くが自動振り分けは CPU）、
  3 = `ONMK_COOLBLUR_NO_GPU` で無効化。呼び出しは最初の描画と
  同じ遅延初期化を行う。
- **誤差の実測**（受け入れ基準＝CPU コア比で max |Δ| ≤ フルス
  ケールの 1 % ≒ 2.55 LSB。この VM の llvmpipe で計測。llvmpipe の
  時間は速度の根拠にならない）：

  | ケース | 寸法 | max \|Δ\| | RMSE | PSNR |
  |---|---|---|---|---|
  | 既定 test01 | 480×270 | 4.80e-5 FS（0.0122 LSB） | 6.4e-7 | 123.9 dB |
  | 既定 test02 | 480×270 | 5.35e-5 FS（0.0136 LSB） | 8.4e-7 | 121.6 dB |
  | 振り切り（Uniform・半径 60）test01 | 480×270 | 6.0e-7 FS（0.0002 LSB） | 9.4e-8 | 140.6 dB |
  | 既定 test01 | 1920×1080 | 1.43e-4 FS（0.0365 LSB） | 1.3e-6 | 117.9 dB |
  | 既定 test02 | 1920×1080 | 1.20e-4 FS（0.0306 LSB） | 1.1e-6 | 119.5 dB |
  | 振り切り（Uniform・半径 60）test01 | 1920×1080 | 1.82e-5 FS（0.0046 LSB） | 4.3e-7 | 127.2 dB |
  | 振り切り（Uniform・半径 60）test02 | 1920×1080 | 4.30e-5 FS（0.0110 LSB） | 6.1e-7 | 124.3 dB |

  最悪でも基準の約 1/70。変更前参照は導入前に FFI 経由で 1080p
  4 ケース（既定＋振り切り × test01/test02）を保存し、FFI 出力が
  コアとビット一致することを捕捉時に検証済み。
- **バックエンドは Vulkan のみ**：wgpu 30 はデフォルト機能を切り、
  `vulkan` + `wgsl` だけを有効化している。理由：wgpu-hal 30 の
  DX12 バックエンドはこのワークスペースの依存グラフでコンパイル
  できない（`windows` クレートの 0.58 / 0.62 が gpu-allocator の
  d3d12 型で衝突する）。対象 GPU（RTX 級のクリエイター PC）は
  全て Vulkan ドライバを持つため v1 の制約として明記する。
  グラフの windows 版が統一されたら DX12 を再検討すること。
  DLL は 303,616 B → 5,325,312 B に太る（wgpu 一式の静的リンク）。
- **速度は実機未検証**：この VM に物理 GPU は無い。机上推定では
  既定 1080p の変換は 2048×2048 が 1 枚（前方 4 回＋ビン約 10 本 ×
  （カーネル 1 回＋逆変換 最大 4 回）≒ 50 回の 2D FFT）と全画素の
  合成パスからなり、RTX 3060（帯域 360 GB/s）で **推定 60〜120 ms
  /frame**（CPU 比で約 20 倍、8〜16 fps 相当）。実測は実機のみ。
- **未検証**（実機＝ユーザーの Windows 機が必要）：RTX 3060 での
  実速度、アダプタ取得（`onmk_coolblur_gpu_status` が 1 を返す
  こと）、YMM4 本体内での GPU 経路の動作とデバイスロスト時の
  CPU 再描画、ハードウェア GPU 機でのフィクスチャテストの
  振る舞い（寸法で CPU 固定のため決定的だが、状態照会の戻り値は
  1 になる）。
