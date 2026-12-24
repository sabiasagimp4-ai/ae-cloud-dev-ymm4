# Track 67: Sa_attractor（アトラクタ・フローワープ）

奇妙アトラクタ（Peter de Jong / Clifford / Svensson / Fractal
Dream）の写像が作る有界なベクトル場で画像をたどらせる。出力画素
ごとに場を Steps 回積分し、歩行の終点の色を拾う（Warped）、歩行
全体に薄くストリークを重ねる（Streaks）、場そのものを描く
（Flow Field）、歩行変位を中グレー基準のマップにする
（Displacement Map）。自作プラグイン Sa_attractor（Sabia_effects
パック、After Effects C++）の移植で、正は
`Sa_attractorMath.h`（306行）＋ `Sa_attractor.cpp` と
`test/test_math.cpp`（410行）。ブリーフと原典ソースは全項目で
一致（食い違いなし）。

## 仕様

| 項目 | 値 |
| --- | --- |
| 表示名 | `Sa_attractor` |
| カテゴリ | `ONMK` |
| マッチ名 | `ONMK Sa_attractor` |
| パラメータ | 14（原典の UI 順そのまま） |
| 入力 | 1（追加レイヤー・複数時刻とも不要） |
| チェックアウト拡大 | 入力・出力とも同マージン：Warped / Streaks のみ `ceil(clamp(Steps × Step Size, 0, 3300)) + 1`（既定 49 px）。2つのマップ出力は 0 |

パラメータ（原典 UI 順）：Attractor（ポップアップ：De Jong /
Clifford / Svensson / Fractal Dream、既定 De Jong）、A / B / C / D
（−4..4、既定 −2 / −2 / −1.2 / 2）、Center（ポイント、既定
50 % / 50 %）、Scale（4..20000、既定 300）、Rotate Flow（角度、
既定 0）、Steps（整数 0..200（0 は変化なし）、既定 24、ダウンスケールしない）、
Step Size（0..16、既定 2）、Modulate By（ポップアップ：None /
Brightness / Darkness / Saturation / Alpha、既定 None）、
Modulation（0..100 %、既定 100）、Output（ポップアップ：Warped /
Streaks / Flow Field / Displacement Map、既定 Warped）、Amount
（0..100 %、既定 100）。

命名について：原典の `Sa_attractor_Names.h` はカテゴリ
`Sabiasagi` / マッチ名 `Sabiasagi Sa_attractor` だが、バッチ2の
統一規則（Track 62–66 と同じ扱い）で ONMK に揃えた。表示名
`Sa_attractor` は原典どおり。

## パイプライン

1. **場**：画素を中心中心の場座標 `u = (x − cx) / Scale` に写し、
   選択中の写像で速度を評価する。速度の大きさは
   `k = min(g, 2) / (2g)` で 2 に制限され（歩行が暴走しない核）、
   Rotate Flow の回転を掛ける。超越関数は `ae_detmath::sin_cos`。
2. **歩行**：Euler 積分で Steps 回、各歩 `Step Size` px。彩度・
   明度などのゲインは開始画素のストレート色から1回だけ読み、
   Warped / Streaks の歩行長だけを変える（マップ出力はゲイン 1
   で、Displacement もゲイン 1 でたどる——原典どおり）。
3. **サンプリング**：バイリニア、外側は透明。Streaks は歩行に
   沿って最大32タップを指数減衰で重ねる。マップ出力は不透明。
4. **合成**：Amount のブレンドは両側プリマルチプライ済み。
   入力デコード／エンコードは kit 経由（8/16/32 bpc）。

ホスト変換は原典の `sa_read_params` どおり：ダウンスケール係数
は両軸平均の1つだけを Scale と Step Size に掛け（Scale の床は
`SCALE_MIN × 0.25`）、Steps は個数なので掛けない。Center は
ダウンスケールせず、SmartRender で出力原点ぶん差し引く
（Track 42 swirl と同じ再基底）。kit の対応：入力・出力の両拡大
は `pre_render_with_margins_and_channel_mask`、SmartRender は
`smart_render_rect_at`。

精度：原典は f32、本移植は f64 ＋ detmath。ネイティブプレビュー
と Windows .aex はビット一致する（下記パリティ）。原典バイナリ
とのビット一致は主張しない——差は下記クロスチェックの残差級に
限る。

原典からの意図的な逸脱は2点だけ：
- `field()` の非有限ガード。原典は NaN だけを見るが、detmath の
  `sin_cos` は非有限入力で (0, 1) を返し、巨大な引数では NaN を
  返しうるため、本移植は有限でない速度をゼロにする（原典が
  ゴミ／NaN を出す入力域でのみ異なる）。
- A..D の読みクランプ。原典の読み経路は A..D をクランプしない
  のでコアも任意の有限値を受け入れる。プレビューだけはホストの
  有効範囲 ±10 にクランプする（ホストが渡しうる値の再現）。

## 検証

- プレビューテスト：`cargo test --release -p attractor_preview`
  → **20/20 合格**（effect テスト 17 + プレビューのパーステスト
  3）。原典 `test/test_math.cpp` の全セクション（[1] 場は有界で
  回転は速度を保存、[2] 4写像は互いに異なる、[3] 歩行は Chebyshev
  到達範囲内に留まり範囲は緩くない、[4] 中心はレイヤーに固定、
  [5] 隣接画素は隣接したまま（60 px 未満）、[6] ゲインは有界で
  正直（HDR クランプ含む）、[7] 場／変位の色、[8] ストリークの
  タップ、[9] 退化パラメータ）を移植したものに加え、レンダレベル
  のテスト（Amount 0 の逐語コピー全出力、Step 0 の恒等、場出力
  の不透明、変位ゼロ＝ [0.5, 0.5, 0.5, 1]、矩形描画＝全体の
  切り取り＋原点シフト、ワーカー不変性、HDR / NaN の有限性、
  マージン式）を含む。
- ビルド：`scripts/cloud/build.sh attractor` →
  `dist/Sa_attractor.aex`（299,008 バイト、sha256
  2d6b91a8148f133ed7bec576ee8dfecf95c7206eb408ca5aba35d888e90a9d18、
  警告なし）。
- パリティ：`scripts/cloud/parity.py attractor` → **26/26 一致**
  （13 ケース × 2 画像、ビット一致）。初回は 22/26 ケースで
  最大 1 LSB の差が出た。切り分けの結果、原因は本トラックでは
  なく AE SDK の仕様：`PF_FloatSliderDef` の `dephault` は
  PF_FpShort（f32）で、値自体は PF_FpLong（f64）のため、未操作の
  スライダ既定値は f32 経由で届く。既定値で f32 に正確でないのは
  C = −1.2 だけで（−1.2000000476837158 になる）、明示設定した
  ケース（clifford / dream）がビット一致だったことと符合する。
  プレビュー側に `host_default`（未設定の float スライダは
  f32 既定値を f64 に広げたもの）を持たせて解決。明示設定値は
  f64 のまま正確に届くことも対照実験で確認した。
- チェック：`scripts/cloud/check.sh dist/Sa_attractor.aex` →
  **7 passed**（depth 8/16/32 パターン＋テスト画像4種）。
- クロスチェック：独立した f32 転写（`local/xcheck/
  attractor_ref.py`、NumPy、原典の f32 算術・バイリニアを再現）
  と中心 480×270 切り抜きで 15 ケース比較（test01 × 10、
  test02 × 3、合成アルファ × 2）。13 ケースは最大 0.54 LSB
  以下（＝出力量子化の床）で 1 LSB 超の画素ゼロ。最悪は
  test02/strong の最大 1.40 LSB・1 LSB 超 0.003 %・4 LSB 超
  ゼロ。残差級はここに固定する：最長歩行（Steps 120 × Step
  Size 4、Scale 120）でのみ、f32/f64 の丸め差が歩行に沿って
  増幅され、サンプル位置が量子化境界をわずかに跨ぐ。
- 実行時間：ネイティブプレビュー既定値で 1170×658 が約 2 秒
  （この VM、共有 1.5 CPU）。
- レンダ：`~/workspace/your_files/showcase/out/67_attractor_
  {A,B,video,pit,yak}.png`（アーカイブ `outputs/58_attractor/`
  にもコピー）。既定値（De Jong / Warped）の見た目：画面全体が
  場に沿って滑らかにかき混ぜられ、直線が曲線になり、渦のある
  絵（pit）では渦が増幅される。歩行がフレーム外に出る四隅は
  透明サンプルの黒い楔になる（原典も同じ挙動。AE 上では下の
  レイヤー／コンポ背景が見える）。顔や被写体は読める範囲に
  留まる、意図どおりの強いワープ。
- AE 本体での実動は未検証（このリポジトリの全トラック共通）。

## YMM4 版

`crates/attractor_ffi/`（C ABI cdylib）+ `ymm4/`（薄い C# プラグイン）で
YMM4 でも動く（Track 16 Spectral で確立した方式。詳細は
`ymm4/README.md` と `crates/attractor_ffi/README.md`）。

パラメーターは AE 順の f64 スロットで渡す。ポップアップは 1 始まりの値、
ポイント（Center）は X, Y の 2 スロットに展開するので、AE パラメーター
14 個に対してスロットは 15 個：

| スロット | 名前 | 単位 | 既定値 |
| --- | --- | --- | --- |
| 0 | Attractor | ポップアップ（1 始まり） | 1 (De Jong) |
| 1 | A | −10〜10（スライダー ±4） | −2 |
| 2 | B | −10〜10（スライダー ±4） | −2 |
| 3 | C | −10〜10（スライダー ±4） | −1.2000000476837158（下記） |
| 4 | D | −10〜10（スライダー ±4） | 2 |
| 5–6 | Center X, Y | フレーム px | (幅/2, 高さ/2) |
| 7 | Scale | px/unit（有効 4–20000、スライダー上限 1000） | 300 |
| 8 | Rotate Flow | 度 | 0 |
| 9 | Steps | 整数 1–200（スライダー上限 100） | 24 |
| 10 | Step Size | px（有効 0–16、スライダー上限 8） | 2 |
| 11 | Modulate By | ポップアップ（1 始まり） | 1 (None) |
| 12 | Modulation | % | 100 |
| 13 | Output | ポップアップ（1 始まり） | 1 (Warped) |
| 14 | Amount | % | 100 |

検証（この VM で実施）：

- FFI テスト **22/22 通過**（うち FFI 固有 5 件、残りはコアの
  test_math 由来テスト）：パリティフィクスチャ（test01・test02、
  パリティ TOML の全 13 ケース）で ABI 出力が `effect::render` と
  ビット一致（タイト＋パディング付きストライド、比較は
  premultiplied 空間 — Warped / Streaks は歩行がフレーム外の透明を
  サンプルするため、不透明入力でも出力 α が 1 未満になる）。
  BGRA8 は Amount 0 でバイト往復が完全一致、float 経路とも一致。
  α=1/2 の premultiplied 往復もビット一致（比較対象はコア出力の
  premultiplied 化）。既定値補完（NULL・短い配列・余分な値）と
  エラーコード 4 種も確認。テスト一式の実行は約 17 分（この VM、
  共有 1.5 CPU。フィクスチャの歩行積分が重いため）。
- `cargo xwin build -p attractor_ffi` で `attractor_ffi.dll`
  （198,144 バイト）を生成（警告なし、エクスポート 3 関数を
  llvm-readobj で確認）。
- C# は YMM4Lite 4.57.0.1 に対して **警告 0 / エラー 0** でビルドでき、
  `user\plugin\AttractorYmm4\` に `AttractorYmm4.dll` と
  `attractor_ffi.dll` を配置済み。
- **YMM4 本体での表示・動作確認は未実施**（実機の Windows で要確認、
  リポジトリ全トラック共通）。特にポップアップ 3 つの表示名、
  Center X / Y の割合指定の効き、C の既定値表示（−1.200 と
  表示される想定）は実機で初確認になる。
- AE 版との差：Scale と Step Size は AE 側でダウンスケール係数
  （`ds`、両軸の平均）により拡縮されるが、ABI に `ds` は無いため
  YMM4 では常時フル解像度（ds=1 相当）で処理する。Steps は個数
  なので AE でも拡縮されない。場はフレーム左上を原点とする
  フレーム座標で計算する（AE 版はレイヤー座標。フルフレームでは
  一致するが、トリミングしたアイテムでは中心の原点がずれる）。
- C の既定値は AE ホストの実挙動に合わせてある：float スライダの
  既定値は f32 の `dephault` を経由するため、未操作の C は
  −1.2 ではなく −1.2000000476837158 で届く（経緯は本 README の
  パリティ節とプレビューの `host_default` 参照）。FFI のスロット
  既定値と C# の既定値の両方をこの値にし、未操作時の描画が
  AE 版（未操作）とビット単位で一致することをテストで固定した。
  明示設定値は AE でもこちらでも f64 のまま正確に届く。
