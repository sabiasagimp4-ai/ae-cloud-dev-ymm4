# 32 AoHue

線画・輪郭が密な領域ほど、その場所の色の鮮やかさ（OKLab の Chroma）を
持ち上げる「イラスト的擬似 AO」。輪郭が集中する建物・木・路面標示などは
色が濃く沈み、平坦な領域は無変化。奥行きや幾何は一切推定せず、
「線が集まっている場所＝窪んでいるはず」という割り切りの効果。
作者自身の AE プラグイン `Sa_aohue`（現行版 = Line Art 経路のみ）の
Rust 移植。かつて原作にあった MoGe-2 / Depth Anything 等の経路は
原作側で削除済みのため復活させていない。CPU の SmartFX、
8 / 16 / 32 bpc、ストレートアルファ。

| | |
|---|---|
| プラグイン | `crates/aohue_plugin` → `AoHue.aex`（表示名 `AoHue`、カテゴリ `ONMK`、マッチネーム `ONMK AoHue`） |
| プレビュー | `crates/aohue_preview`（プラグインの `effect.rs` をそのまま取り込む） |
| 画像処理 | `crates/aohue_plugin/src/effect.rs`（ユニットテストもここ） |
| AE との受け渡し | `crates/aohue_plugin/src/lib.rs` |
| 原作 | `Sa_aohue`（`src/core.h` のコア 205 行 + `src/Sa_aohue.cpp` の AE グルー） |

## 使い回している部品

`ae_plugin_kit`:

- `image`、`geometry`（`Region`）、`parallel::for_each_row_chunk`（画素単位の段を行並列）
- `imaging` の sRGB 対（`srgb_to_linear` / `linear_to_srgb`）— 原作の
  `decode` / `encode` と同じ曲線
- `ae::pre_render_with_margin` / `ae::smart_render_region`（レイヤー全体をもらって範囲を切り出す）

超越関数は `ae_detmath`（cbrt は `pow_signed(x, 1/3)`、マスクのガンマは
`pow`、sRGB 対も内部は `ae_detmath::pow`。libm を使わない決定的な実装で、
プレビューと `.aex` のビット一致を保つ）。それ以外は f32 の四則と
`sqrt` だけ（累積の順序も固定）。

OKLab 変換と「有効重み付き三重ボックスブラー」は原作 `core.h` の
定数・手順のまま `effect.rs` に置いた（`ae_color` の Oklab は f64 で
定数も汎用化されているため、原作 f32 パイプラインの再現には使わない）。
切り出しは後続トラック（displaceedge 等）が再利用する時点で検討する。

## しくみ

原作のパイプラインをそのままパラメーター化したもの。

1. **場の構築**: 入力の OKLab `L`（`RGB Encoding` に従い、sRGB では
   ストレート色を 0..1 に切ってからデコード、Linear では生のまま）と、
   有効平面（= アルファ）を作る。
2. **線検出**: `dog = disc(1.0) − disc(1.6)`（厳密 AA 円盤平均、
   有効画素重み付き、端は複製）を `Line Threshold × 0.03` で二値化。
   `Invert Lines` で勾配のどちら側を線とするか切り替える。
3. **疑似 Cavity**: 二値マスクを `Radius` でブラー（有効重み付き
   ボックス ×3 往復、prefix sum、窓は端で切り詰め）し、
   `mask^(1/Contrast)` のガンマを掛ける。
4. **合成**: 画素ごとに、OKLab の a/b を `1 + Amount × mask` まで
   拡大しても色域内に収まる最大ゲインを二分探索（12 回固定）で求めて
   適用する。色域外（HDR・負値）の色、アルファ 0、マスク 0 の画素は
   そのまま通す。`Output Mode` でマスク自体の表示（`Lines` /
   `Lines Inverted`）もできる。

### 原作のクセ（バグごと再現したもの）

原作 `docs/KNOWN_ISSUES.md` で実測・記録されている挙動は、見た目を
変えないために**直さず再現**した。テストで固定してある。

| クセ | 内容 |
|---|---|
| 1-1 | 半径 1 の円盤は中心 1 タップに縮退する。つまり線検出は名目上の DoG ではなく「元の L − 9 タップ pillbox 平均」という固定 3×3 ハイパス |
| 2-1 | ブラーの box 半径は `max(1, round(Radius/√3))` に量子化される。Radius 1〜2.59 は完全に同じ出力 |
| 2-5 | 円盤段は端画素を複製し、ボックス段は窓を切り詰める。同一パイプライン内で境界処理が不統一なまま |
| 3-3 | 色域探索は目標ゲインが色域内でも常に 12 回回り、適用ゲインは目標より僅かに小さい（最大で 0.02% 程度） |
| 2-6 | `Radius` は AE の縮小率で割り引かない（原作も追従していない） |

既知の性質として、実写ノイズのある平坦部では検出器が線と誤認して
薄くマスクが立つことがある（原作 KNOWN_ISSUES 1-2、現行検出器の
仕様）。`Line Threshold` を上げると弱い本物の線ごと減る。

### アルファ・HDR

- 色はストレートのまま処理し、**アルファは変更しない**（先に有限化し、
  0〜1 に切るだけ）。アルファはそのまま有効平面になる（原作が
  プリマルチプライ済みソースのアルファから作るのと同じ）。
- 値は先に有限化する（NaN は 0）。色域外の色は合成段でそのまま通る
  ため、HDR の画素も有限のまま保持される（テストで確認）。

### プレビューの画質と部分レンダー

- SmartPreRender で**レイヤー全体**をもらい、全体を処理してから要求範囲を
  切り出す（部分レンダーは全体レンダーの同じ画素とビット単位で一致）。
- `Radius` は**描画画素そのまま**（AE の縮小率で割り引かない。原作と同じ）。

### 速さ（ネイティブ、この VM で実測）

既定設定で 1170×656 が約 0.6 秒（並行ジョブとの競合込み）。支配的なのは
合成段の画素ごとの二分探索（fromLab ×12）で、マスク 0 の画素は
探索ごと省略される。ブラーは prefix sum のため `Radius` に依らず一定。

## パラメーター

原作 AE 版と同一の並び・名前・範囲・既定値。

| # | 名前 | 種類 | 既定値 |
|---|---|---|---|
| 1 | Amount | 0〜1000%（スライダー 0〜200%、目標ゲイン `1 + Amount × mask`） | 100% |
| 2 | Radius | 0〜512（スライダー 0〜128、Cavity ブラーの広がり。0.5 未満でブラーなし） | 24 |
| 3 | Contrast | 0.1〜10（スライダー 0.1〜4、マスクのガンマ `1/Contrast`。0 は除算になるため下限 0.1） | 1 |
| 4 | Output Mode | Composite / Lines / Lines Inverted | Composite |
| 5 | Invert Lines | チェックボックス（線とする勾配の側） | オフ |
| 6 | Line Threshold | 0〜100%（DoG 切り捨て `× 0.03`） | 50% |
| 7 | RGB Encoding | sRGB / Linear sRGB | sRGB |

インデックスと変数名は公開後に変えない（`docs/parameter-compatibility.ja.md`）。

## 確認

```bash
cargo test --release --locked -p aohue_preview
cargo run --release --locked -p aohue_preview -- --set "Output Mode=Lines Inverted"
cargo run --release --locked -p aohue_preview -- --set "Amount=250" --set "Radius=48" --set "Contrast=2"
scripts/cloud/build.sh aohue                               # dist/AoHue.aex
scripts/cloud/check.sh dist/AoHue.aex --depths 8,16,32
python3 scripts/cloud/parity.py aohue
```

原作との一致の基準（プロジェクト索引の決定）: 原作バイナリとの
ビット一致は狙わない（原作は libm 前提）。代わりに

- **参照実装との許容誤差一致**: `core.h` を NumPy（float32）で独立に
  実装し直した参照と、合成テスト画像（グラデーション＋線画＋平坦部＋
  ノイズ）で比較。既定 / 強め（Amount 250・Radius 48・Contrast 2）/
  Lines Inverted / Linear+Invert の 4 ケースとも最大 1 LSB・平均
  0.00 LSB（8bit 換算）。
- **性質テスト**（下記ユニットテスト）。
- **見た目**: アニメ 2 枚・実写 1 枚・動画フレームで、線密部だけ
  クロマが上がり平坦部が無変化であることを確認。

ユニットテスト:
- 既定値が原作と一致する（Amount 100%、Radius 24、Contrast 1、
  Line Threshold 50%、しきい値スケール 0.03、探索 12 回）。
- 半径 1 円盤 = 中心 1 タップ、半径 1.6 円盤 = 9 タップ
  （中心 1 / 辺 0.6 / 角 0.185787、合計 4.143）であること（クセ 1-1）。
- Amount = 0 で恒等。平坦画像はどの設定でも恒等（Composite）。
- グレースケールは増幅しても変わらない（a/b の浮動小数ダスト
  5e-6 未満）。色域外・アルファ 0 の画素はそのまま通る。
- 線の近くでクロマが増え、色相（a:b 比）と L は保たれる。
  小さい Radius では線から離れた画素がビット単位で無変化。
- Lines / Lines Inverted はマスクとその反転で、互いに補数。
  平坦画像ではそれぞれ全面 1 / 0。
- Invert Lines で検出される側が入れ替わる（ステップエッジ）。
- Radius 1 / 2 / 2.5 の出力がビット単位で一致し、2.6 で変わる
  （クセ 2-1）。
- 半透明側は有効重みで効き、透明半分に線は立たない。
- アルファは一切変わらない。部分レンダー = 全体レンダーの切り出し、
  スレッド数によらず同じ、HDR・NaN でも有限値。
- OKLab の往復（to_lab ∘ from_lab）が 1e-5 以内で戻る。

## 制限

- 検出器は固定 3×3 ハイパスのため、線の太さ・向きで応答が変わる
  （原作 KNOWN_ISSUES 1-3）。太い線は輪郭の両側だけが線になる。
- 色域は SDR 前提。色域外の色には効果が掛からない（原作仕様）。
- After Effects 本体ではまだ確認していない（L4）。

## YMM4

Spectral パターンの移植がある：`crates/aohue_ffi`（この `effect.rs` を
包む C ABI cdylib）と `ymm4/` の薄い C# プラグイン（アセンブリ／配置
フォルダ `AoHueYmm4`、表示名 `AoHue`）。スロット写像は AE パラメーター
順の f64 で、色・ポイントは無いので **7 スロット**（Amount % /
Radius / Contrast / Output Mode ポップアップ / Invert Lines 0-1 /
Line Threshold % / RGB Encoding ポップアップ、
`onmk_aohue_param_count`）。変換は AE 境界（プラグイン lib.rs の
`settings()`、プレビューの `parse_settings` と一致）の鏡写し：% は
/100 して f64 で有効範囲へクランプ後に f32 化、ポップアップはコアの
`from_popup`、RGB Encoding は値 2 のときだけ Linear。既定値はすべて
f32 / f64 両方で正確（100 / 24 / 1 / 1 / 0 / 50 / 1）で、AE は既定値を
コアの f32 から広げて登録するため Track 67 型の f32 ワイドニング罠は
存在しない。テストで `default_slots() == DEFAULTS` と
`settings_from(NULL) == Settings::default()` を固定している。
角度パラメーターは無いので AE の 16.16 固定小数点の問題も無い。

時間・状態の要素は無い：コアは (画像, パラメーター) の純粋関数なので
標準のステートレス ABI がそのまま使える。アルファの扱いがこの
トラックの要点：コアは入力アルファを有効平面として使い、線検出の
円盤平均も cavity ブラーも有効重み付きなので、α=0 画素の隠れた色は
マスクに寄与せず、合成でも α=0 画素は素通しになる。したがって
premultiplied 経由で隠れた色が復元できなくても Composite の出力は
premultiplied 形で一致し、Lines 系のマスク表示も隠れた色に依存しない
（FFI README に詳述）。AE との仕様差：ダウンスケール係数は AE 境界にも
存在しない（Radius は描画画素単位で原作・AE 版とも拡縮しない）ので
ABI に無いことで失うものは無いが、母集団は AE のレイヤー全体に対して
こちらはアイテムのフレームになる。

検証（この VM）：FFI テスト **22/22 パス**（`cargo test --release -p
aohue_ffi` ＝ FFI 5 + コア 17 をコンパイルイン。フィクスチャテストは
パリティ TOML の全 6 ケース × test01/test02 × タイト＋パディング付き
ストライドで `effect::render` とビット一致。恒等は Amount = 0）。
`cargo xwin build` で `aohue_ffi.dll`（241,152 B、エクスポート 3 点を
確認、警告 0）。C# プラグインは YMM4Lite 4.57.0.1 に対して
**警告 0 / エラー 0** でビルドでき、両 DLL が
`user/plugin/AoHueYmm4/` に配置された。

### 未確認

- YMM4 本体での表示・動作確認は未実施（実機の Windows 機が必要。
  ロールアウト全トラック共通）。実機での初確認事項：Output Mode
  ポップアップの表示名、Invert Lines のトグル表示、アイテムが
  フレーム全体でない場合のマスクの端の効き、透明部分を含む素材での
  見た目。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、Intel Xeon 2.3 GHz（Linux の仮想マシン）の 4 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。出力は全パターンで旧版とバイト単位で同じ（BGRA8 と RGBA32F の計 7 入力で確認）。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 239.63 | 89.35 | 15.31 | **15.65×** |
| Output=Lines | 129.28 | 69.10 | 9.67 | **13.37×** |
| Output=LinesInverted | 126.93 | 67.11 | 9.78 | **12.98×** |
| InvertLines=1 | 239.34 | 89.01 | 15.13 | **15.82×** |
| Encoding=Linear | 148.08 | 65.39 | 15.33 | **9.66×** |
| Amount=0 | 10.60 | 10.30 | 0.35 | **29.89×** |
| Amount=400 | 249.42 | 90.57 | 15.30 | **16.30×** |
| Radius=0 | 137.98 | 72.22 | 9.64 | **14.31×** |
| Radius=4 | 234.51 | 86.62 | 14.42 | **16.26×** |
| Radius=200 | 273.61 | 94.15 | 17.63 | **15.52×** |
| Contrast=0.5 | 258.83 | 87.67 | 17.84 | **14.51×** |
| Contrast=4 | 265.19 | 85.63 | 18.16 | **14.60×** |
| LineThreshold=0 | 273.24 | 91.15 | 17.88 | **15.28×** |
| LineThreshold=100 | 229.42 | 86.00 | 14.46 | **15.87×** |
<!-- speed:end -->
