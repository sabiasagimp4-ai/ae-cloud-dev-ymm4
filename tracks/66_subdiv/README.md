# Track 66: Sa_subdiv（四分木モザイク）

画像の情報量が多い領域だけ正方形を再帰分割していく階層モザイク。
詳細チャンネル（輝度／彩度／アルファ）の分散が Threshold を超える
セルを Min Cell まで4分割し続け、顔や文字は細かく、空は大きな
一枚のまま残る。自作プラグイン Sa_subdiv（Sabia_effects パック、
After Effects C++）の移植で、正は `Sa_subdivMath.h`（348行）＋
`Sa_subdiv.cpp` の3パスと `test/test_math.cpp`（449行）。

## 仕様

| 項目 | 値 |
| --- | --- |
| 表示名 | `Sa_subdiv` |
| カテゴリ | `ONMK` |
| マッチ名 | `ONMK Sa_subdiv` |
| パラメータ | 9（原典の UI 順そのまま） |
| 入力 | 1（追加レイヤー・複数時刻とも不要） |
| チェックアウト拡大 | 入力・出力とも同マージン：`ceil(clamp(root + 2, 0, 600)) + 1`（既定 root 96 → 99 px） |

パラメータ（原典 UI 順）：Detail From（ポップアップ：Luminance /
Saturation / Alpha、既定 Luminance）、Threshold（0..100 %、スライダ
0..40 %、既定 16 %＝内部標準偏差 0.08、表示→内部換算 ×0.5）、
Min Cell（整数 1..512、スライダ 1..32、既定 6）、Depth（整数 0..8（0 は均一グリッド）、スライダ 0..6、
既定 4）、Output（ポップアップ：Flat / Outlined / Wireframe /
Source With Grid、既定 Outlined）、Border Width（0..32 px、スライダ
0..4、既定 1.0）、Border Color（既定 黒）、Gap（0..64 px、スライダ
0..8、既定 0）、Amount（0..100 %、既定 100）。

命名について：原典の `Sa_subdiv_Names.h` はカテゴリ `Sabiasagi` /
マッチ名 `Sabiasagi Sa_subdiv` だが、バッチ2の統一規則（Track 62
contour・63 pixelcomp・64 relief・65 repeat と同じ扱い）で ONMK に
揃えた。表示名 `Sa_subdiv` は原典どおり（原典自身が「"2" サフィックス
なしの新規エフェクト」と明記）。

ブリーフとの差異（原典ソース優先で解決）：
- マージン式。ブリーフは「halo = ルートサイズ＋1」と要約していたが、
  原典は `sa_sd_margin` = root + 2 を PreRender で
  `ceil(clamp(m, 0, 600)) + 1` とする（既定で 99 px）。原典どおり実装。
- ルート上限。ブリーフの「上限600にクランプ」はマージン側のクランプ
  （SA_SD_MAX_MARGIN）の話で、ルート自体の上限は SA_SD_ROOT_MAX =
  512 px（Min Cell 64 × Depth 6 は Depth が 3 に減り root 512）。
  原典どおり実装し、テストでも固定した。

## パイプライン

1. **レベル0**：Min Cell ごとの平均色（プリマルチプライ済み）と
   詳細チャンネルの1・2次モーメント（詳細値はストレート色から読む。
   プリマルチプライ済みで読むと柔らかいマット境界が輝度の硬い縁に
   見え、四分木が絵ではなくマットを追うため）。セルが入力に一部
   しか掛かっていない場合も割り算はセル全面積で、外側は空として
   平均が薄まる（原典どおり）。
2. **縮小**：各レベルは子4つの単純平均。分散そのものではなく
   モーメントを運ぶので、任意ノードの標準偏差が
   `sqrt(E[q²] − E[q]²)` の1引き算で出る（分散の平均は親の分散に
   ならない、というのが原典の設計の核）。
3. **描画**：各画素が自分のルートを降下し、止まったリーフを描く。
   合成はストレート色の上で行い、出力時に再プリマルチプライする
   （ストレートな枠色をプリマルチプライ済みの塗りに混ぜると、
   半透明リーフで枠が暗くなるため）。Amount のブレンドは両側
   プリマルチプライ済み。

**全面ルートを捨てた設計**：教科書どおりの「フレーム全体を1ルート」
はタイル描画と両立しないため、ルートは `Min Cell × 2^Depth` の
固定グリッド（レイヤー座標に固定）で、各ルートを独立に分割する。
ピラミッドは必ず whole roots で組む——部分的なルートは数値が
変わり、タイルと全面で絵が割れる。Depth の実効値は Min Cell との
純関数（root が 512 を超える分だけ減る）で、フレームや矩形に
依存しないことも原典テスト [2] の主張どおり固定した。

ホスト変換は原典の `sa_read_params` どおり：ダウンスケール係数は
両軸平均の1つだけ（セルを正方形に保つため）。Min Cell は係数を
掛けて四捨五入し、スライダ最小 4 を割って床 1 まで許す。Border /
Gap は係数を掛けるだけ。Depth は個数なのでスケールしない。
Threshold は表示 % を 0..1 にクランプしてから ×0.5 する順序も
原典どおり。

kit の対応：入力・出力の両拡大は
`pre_render_with_margins_and_channel_mask`（Track 42 swirl /
49 xdog と同じ対）、SmartRender は `smart_render_rect_at` で
入力・出力両原点を受け取る。非対称マージンは不要だったので
Track 65 の kit 拡張は使っていない。

精度：原典は f32、本移植は f64。超越関数は sqrt（IEEE 正確）のみ
なので、ネイティブプレビューと Windows .aex はビット一致する。
原典との差はモーメント和の丸め（1e-7 級）に限られ、標準偏差が
Threshold からその距離内にあるノードでのみ分割判定が反転しうる
（下記クロスチェックでは反転ゼロ）。

## 検証

- プレビューテスト：`cargo test --release -p subdiv_preview` →
  **18/18 合格**（effect テスト 15 + プレビューのパーステスト 3）。
  原典 `test/test_math.cpp` の全セクション（[1] 詳細チャンネルの
  範囲、[2] 深さ予算は2パラメータの純関数（全組合せ網羅）、
  [3] ピラミッド配置、[4] モーメントがピラミッドを登っても分散が
  一致（f64 化で誤差 1e-9 未満まで改善）、[5] リーフは格子の
  正方形で点を内包、[6] 窓と全体の一致、[7] Gap と枠の同心性）を
  移植したものに加え、レンダレベルのテスト（Amount 0 の逐語
  コピー、枠なし Wireframe の全面透明、単色での Flat 恒等、
  枠なし Source With Grid の原画恒等、矩形描画＝全体の切り取り
  ＋原点シフト、ワーカー不変性、マージン式、sanitize）を含む。
- ビルド：`scripts/cloud/build.sh subdiv` → `dist/Sa_subdiv.aex`
  （291,328 バイト、sha256
  7284e99a62d2d84f348be37e1df0dccb856b60fa5d3d42ab20161c23f37ce3f3、
  警告なし）。
- パリティ：`scripts/cloud/parity.py subdiv` → **24/24 一致**
  （12 ケース × 2 画像、ビット一致）。色パラメータは aexlo の
  `[r, g, b]` 配列記法でケースに入れた（wire_red / gap_blue）。
- チェック：`scripts/cloud/check.sh dist/Sa_subdiv.aex` →
  **7 passed**（depth 8/16/32 パターン＋テスト画像4種）。
  ポイズンピクセルの指摘なし。
- クロスチェック：独立した f32 転写（`local/xcheck/subdiv_ref.py`、
  原典の f32 算術・行優先の蓄積順を再現）と 2 入力 × 9 ケースで
  比較。合成画像（グラデ＋円盤＋アルファ穴＋半透明帯）と
  anime_pit 縮小、ケースは defaults / flat_sat / wire_red /
  grid_gap / alpha_det / amount50 / deep_small（Min Cell 4・
  Depth 6）/ coarse / thresh_hi。全ケース最大 1 LSB・平均
  0.016 以下、1 LSB を超える画素ゼロ。残差は PNG 量子化境界での
  f32/f64 丸め差のみで、分割判定の反転は起きていない。
- 実行時間：ネイティブプレビュー既定値で 1170×658 が約 0.05 秒
  （この VM、共有 1.5 CPU）。
- レンダ：`~/workspace/your_files/showcase/out/66_subdiv_{A,B,video,
  pit,yak}.png`（アーカイブ `outputs/57_subdiv/` にもコピー）。
  既定値（Outlined）の見た目は意図どおり：平坦な壁や空は大きな
  一枚のタイルのまま、顔・文字・輪郭のある部分は最小 6 px セル
  まで分割され、階層が黒枠で読める。平色の平均化も原画の色調を
  保っている。
- AE 本体での実動は未検証（このリポジトリの全トラック共通）。

## YMM4 版

`crates/subdiv_ffi/`（C ABI cdylib）+ `ymm4/`（薄い C# プラグイン）で
YMM4 でも動く（Track 16 Spectral で確立した方式。詳細は
`ymm4/README.md` と `crates/subdiv_ffi/README.md`）。

パラメーターは AE 順の f64 スロットで渡す。色（Border Color）は
R, G, B の 3 スロットに展開するので、AE パラメーター 9 個に対して
スロットは 11 個：

| スロット | 名前 | 単位 | 既定値 |
| --- | --- | --- | --- |
| 0 | Detail From | ポップアップ（1 始まり） | 1 (Luminance) |
| 1 | Threshold | %（スライダー 0–40、有効 0–100） | 16 |
| 2 | Min Cell | px（有効 4–64、スライダー 4–32） | 6 |
| 3 | Depth | 整数 1–6 | 4 |
| 4 | Output | ポップアップ（1 始まり） | 2 (Outlined) |
| 5 | Border Width | px（有効 0–8、スライダー 0–4） | 1 |
| 6–8 | Border Color (R, G, B) | 各 0–1 | (0, 0, 0) |
| 9 | Gap | px（有効 0–16、スライダー 0–8） | 0 |
| 10 | Amount | % | 100 |

検証（この VM で実施）：

- FFI テスト **20/20 通過**（うち FFI 固有 5 件、残りはコアの
  test_math 由来テスト）：パリティフィクスチャ（test01・test02、
  パリティ TOML の全 12 ケース）で ABI 出力が `effect::render` と
  ビット一致（タイト＋パディング付きストライド、比較は
  premultiplied 空間）。BGRA8 は Amount 0 でバイト往復が完全一致、
  float 経路とも一致（Wireframe の α<1 ケースでも確認）。α=1/2 の
  premultiplied 往復もビット一致（比較対象はコア出力の
  premultiplied 化）。既定値補完（NULL・短い配列・余分な値）と
  エラーコード 4 種も確認。
- `cargo xwin build -p subdiv_ffi` で `subdiv_ffi.dll`（198,144 バイト）
  を生成（警告なし、エクスポート 3 関数を確認）。
- C# は YMM4Lite 4.57.0.1 に対して **警告 0 / エラー 0** でビルドでき、
  `user\plugin\SubdivYmm4\` に `SubdivYmm4.dll` と `subdiv_ffi.dll` を
  配置済み。
- **YMM4 本体での表示・動作確認は未実施**（実機の Windows で要確認、
  リポジトリ全トラック共通）。特に Border Color の
  `[ColorPicker]` 既定値（黒）とポップアップ 2 つの表示名は
  実機で初確認になる。
- AE 版との差：Min Cell・Border Width・Gap は AE 側でダウンスケール
  係数（`ds`）により拡縮されるが、ABI に `ds` は無いため YMM4 では
  常時フル解像度（ds=1 相当）で処理する。ルート格子は AE では
  レイヤー座標に固定されるが、YMM4 ではアイテムのフレーム左上が
  原点になるため、トリミング時は位相がずれうる。コアは f64 通し
  （Threshold の内部標準偏差も f64）なので、% 既定値に f32 拡幅の
  問題は無く、Threshold の既定スロットは AE 版自身の式
  （0.08 / 0.5 × 100）で正確に 16 になる。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、Intel Xeon 2.3 GHz（Linux の仮想マシン）の 4 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。出力は全パターンで旧版とバイト単位で同じ（BGRA8 と RGBA32F の計 7 入力で確認）。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 65.00 | 3.63 | 2.49 | **26.10×** |
| DetailFrom=Saturation | 65.14 | 3.83 | 2.43 | **26.86×** |
| DetailFrom=Alpha | 58.46 | 2.80 | 1.41 | **41.49×** |
| Output=Flat | 58.37 | 3.66 | 2.43 | **24.01×** |
| Output=Wireframe | 58.59 | 3.98 | 2.53 | **23.13×** |
| Output=SourceWithGrid | 61.22 | 3.40 | 2.88 | **21.26×** |
| Threshold=0 | 61.95 | 3.97 | 2.55 | **24.34×** |
| Threshold=40 | 53.75 | 3.44 | 1.87 | **28.75×** |
| MinCell=1 | 84.14 | 12.58 | 3.86 | **21.78×** |
| MinCell=32 | 56.96 | 2.71 | 1.41 | **40.40×** |
| Depth=0 | 50.21 | 4.38 | 2.27 | **22.16×** |
| Depth=8 | 63.11 | 3.49 | 2.15 | **29.29×** |
| BorderWidth=0 | 54.07 | 3.51 | 2.19 | **24.67×** |
| BorderWidth=4 | 58.35 | 3.71 | 2.25 | **25.92×** |
| Gap=4 | 54.81 | 3.56 | 2.42 | **22.67×** |
| Amount=0 | 56.12 | 0.64 | 0.47 | **120.48×** |
| Amount=50 | 56.71 | 4.12 | 3.58 | **15.84×** |
<!-- speed:end -->
