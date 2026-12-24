# Track 36 — CoolBlur

スペクトル分散レンズブラー。自作プラグイン cool_blur（C++ AE）の
Rust 移植に、YMM4 版 Sa_coolblur にしかない玉ボケ強調を統合したもの。
RGB を3つの異なる半径（内側／中間／外側タップ，分散カラーで混合）で
ぼかすため、合焦面から外れた領域が実レンズのように色縁取りする。
合焦面は直線帯・円盤・深度レイヤー・全面から選べる。ハイライトは
ピボット冪ブーストで持ち上げてからぼかし、処理はリニアライトで
行う。大きな半径は FFT レイヤーエンジン（対数間隔の半径ビン＋
画素ごとのハット補間）、小さい半径は正確／Vogel 円盤ギャザー。

## 仕様

| 項目 | 内容 |
|---|---|
| 表示名 / カテゴリ | CoolBlur / ONMK |
| マッチ名 | `ONMK CoolBlur` |
| 入力 | レイヤー全体（SmartFX、全体マージン）＋ Depth Layer（任意） |
| ビット深度 | 8 / 16 / 32 bpc |
| アルファ | 中間タップ半径でぼかした入力アルファ（色分解なし） |

## パラメータ（原典の登録順＋玉ボケ強調、全 24 個）

グループトピックは省略（リポジトリのフラットリスト規約）。原典の
Use GPU（CPU 固定のため）と Downsample（AE 自身の解像度制御に代替）
は移植しない。Bokeh Emphasis は YMM4 版のみに存在した玉ボケ強調で、
Highlight Threshold の直後（#15）に挿入した。0 では AE 原典と
一致する。

| # | 名前 | 型 | 範囲 | 既定値 |
|---|---|---|---|---|
| 1 | Focus Mode | popup | Linear / Radial / Depth Map / Uniform | Linear |
| 2 | Focus Center | point | レイヤー px（既定は 50 %, 50 %） | 中央 |
| 3 | Focus Width | float | 0–4000 | 200 |
| 4 | Feather | float | 0–2000 | 300 |
| 5 | Angle | angle | — | 0 |
| 6 | Invert | checkbox | — | off |
| 7 | Depth Layer | layer | — | なし（深度なし＝全面シャープ） |
| 8 | Focus Distance | float | 0–1 | 0.5 |
| 9 | Focus Range | float | 0–1 | 0.1 |
| 10 | Depth Feather | float | 0–1 | 0.2 |
| 11 | Max Radius | float | 0–400（スライダ 0–100） | 20 |
| 12 | Bokeh Edge | float | −100–100（内部 /100） | 0 |
| 13 | Highlight Boost | float | 0–100（内部 /100） | 30 |
| 14 | Highlight Threshold | float | 0.05–1 | 0.8 |
| 15 | Bokeh Emphasis | float | 0–200（内部 /100） | 0 |
| 16 | Dispersion | float | 有効 ±1000（スライダ ±200、内部 ×0.003） | 25 |
| 17 | Anamorphic Ratio | float | 0.5–2.0 | 1.0 |
| 18 | Show Focus Map | checkbox | — | off |
| 19 | Quality | popup | Fast / Balanced / High | Balanced |
| 20 | Disperse Color 1 (Inner) | color | — | 赤 |
| 21 | Disperse Color 2 (Mid) | color | — | 緑 |
| 22 | Disperse Color 3 (Outer) | color | — | 青 |
| 23 | Edge Repeat | checkbox | — | on |
| 24 | Linear Light | checkbox | — | on |

Focus Width / Feather / Max Radius は原典 PreRender と同様に AE の
ダウンサンプル比でスケールする（Focus Center はレイヤー座標のまま）。

## パイプライン

1. **読み取り** — ストレート → 乗算済み。Linear Light 時は非乗算化 →
   sRGB → リニア → 再乗算化（原典 `ReadWorld`）。
2. **フォーカスマップ** — 画素中心座標で量 0..1 を計算。Linear は帯の
   半幅 = Focus Width × 0.5、Radial は Focus Width そのものが半径
   （原典の非対称は仕様として再現）。Depth は深度画素（乗算済み）の
   Rec.709 輝度。サイズが違う深度は正規化座標で写像。深度レイヤー
   未設定時は全面シャープ（原典どおり）。
3. **ブースト** — γ = 1 + boost × 4、ピボット冪 `p·(v/p)^γ` を
   ぼかし前に適用し、後に逆変換。ぼけていない画素は数学的に復元。
4. **エンジン選択** — 実効半径 `max_radius × (1 + |dispersion|)` が
   8 未満ならギャザー、以上なら FFT。
   - ギャザー：小半径は楕円内の正確タップ（AA リム付き）、大半径は
     Vogel 螺旋（64/128/256、重心を引いて対称化）。重みはエッジ形状
     （−1 ソフト .. +1 リング）で整形し、自身の和で正規化。
   - FFT：半径ビン（1 から Quality 比率で対数間隔、最終ビンは
     r_top ちょうど）ごとに全画面を畳み込み、画素ごとに自半径を
     挟む2ビンを補間。カーネルはギャザーと同じエッジ形状＋AA の
     円盤。パディングは Edge Repeat で複製、off でゼロ。
5. **玉ボケ強調**（YMM4 由来）— ブースト済み画像からハイライトを
   分離（直輝度の smoothstep マスク）し、中間半径でぼかして
   逆ブースト、ストレート色同士をスクリーン合成。分離は画素単位・
   ギャザーは線形なので「分離してからぼかす」は HLSL の強調
   ギャザーと等価。ハイライト側の Vogel 数は Quality 段
   （128/256/512）固定（HLSL の enhanced 経路どおり）。
6. **書き戻し** — Linear Light の逆変換 → 非乗算化。

## FFT エンジン（2026-11-28 の CPU 最適化ラウンドで置き換え）

当初は Track 13（L0）の決定的 1 次元 FFT `ae_l0::fft::Fft`（f64、
複素行）の上に 2 次元レイヤーエンジンを載せていたが、CPU 最適化
ラウンドでトラック内の `crates/coolblur_plugin/src/layer_fft.rs` に
置き換えた（`ae_l0` 自体は無変更。共有するのは回転因子
`ae_l0::fft::root` だけ）。中身：

- 複数系列を同時に変換するバッチ型 Stockham FFT（基数 4/2/3/5、
  re/im 分離格納、f32/f64 ジェネリック）。バタフライはレーン方向の
  ループでベクトル化される。
- 実 2 次元変換：2 行を 1 本の複素行に詰め、`px/2+1` 列の半
  スペクトルだけを保持。列は L2 に収まる 16 列ストリップで変換。
- カーネルスペクトルは円盤のタップから直接作る（x・y それぞれに
  偶関数なのでスペクトルは実数：x は短いコサイン和、y は 2 列を
  詰めた 1 回のバッチ FFT）。ビンごとの 2 次元順変換は不要。
- ビンごとに「乗算 → 列逆変換 → 行逆変換 → クロップ → ハット補間
  蓄積」を融合し、重みが 0 でない行（とビン）だけを逆変換する。
- 入力アルファが定数なら変換しない（Edge Repeat ありは恒等、
  なしは総和表によるカーネル質量）。
- 精度方針：ハイライトブーストが有効なフレームは f64（逆ブーストの
  傾きが 0 で無限大のため、f32 の FFT 丸めノイズが暗部で持ち上がる。
  詳細と測定値は `PERF_REPORT.md`）、ブーストなしのときだけ f32。

結果は原典実装（変更前の本トラック）に対し max |Δ| < 1e-5（実画像）。
ギャザー経路は変更前とビット一致。

2026-11-28 の近似ラウンドで `ae_l0` には f32 FFT レーン
（`ae_l0::fft32`）が追加されたが、使うのは Track 13 の L0 ソルバだけ
で、本トラックは従来どおり f64 の `ae_l0::fft::Fft` のみを使う。
このため本トラックの出力は変更前とバイト単位で一致し（1080p 既定と
Uniform 半径 60 の 2 ケース × 2 枚で検証）、速度も不変
（プロセス CPU 21.37 秒 → 21.38 秒／8.21 秒 → 8.31 秒）。

## 移植メモ（原典からの差異・仕様として残した癖）

- 分散カラーの正規化：負値は 0 クランプ、全ゼロなら単位 RGB に
  フォールバック、どのタップからも供給されないチャンネルは 0
  （黒）になる。原典どおり。
- アルファは色分解せず中間タップ・無ブーストの入力から取る。
- Show Focus Map は量をそのままグレースケールで出し、Linear
  Light の影響を受けない。原典どおり。
- FFT ビンの bracket は原典の線形探索（最初に一致した区間）を
  そのまま写した。ビン境界の重なりは影響しない。
- 原典の GPU 経路（品質段のタップ数など）は CPU 移植の対象外。
  YMM4 版のダウンスンプル経路も GPU 性能機能のため移植しない。
- 参照標準はビット一致ではなく、参照実装（C++ から独立に転記した
  NumPy）＋プロパティテスト＋見た目（調査インデックスの決定）。

## テスト

`cargo test -p coolblur_preview`（effect の単体・プロパティテスト
込み）：恒等性（半径 0／全面シャープ）、両エンジンの平坦フィールド
保存、深度レイヤー欠落時のフォールバック、深度の遠側だけがぼける
こと、ワーカー数不変性、領域＝全体の切り出し、HDR/NaN の有限性、
compute_bins と fft_good_size の総当たり照合、wnorm のフォール
バック、強調が暗くしないこと、f32/f64 レイヤーエンジンの一致、
定数アルファ近道と変換経路の一致、レイヤー FFT の素朴 DFT 照合と
直接畳み込み照合、ワーカープールの全項目実行とパニック伝播。
全 22 件合格（2026-11-28 時点）。

検証結果（2026-11-26）：

- パリティ（preview ⇔ .aex、1920×1080 × 2 枚 × 9 ケース）：
  18/18 ビット一致。
- check.sh（8/16/32 bpc、strict）：15/15 PASS。
- C++ から独立に転記した NumPy 参照実装との照合（合成画像
  96×72＋合成深度マップ）：ギャザー（Linear）max 0 LSB、
  深度ギャザー max 0 LSB、FFT（Uniform r30）max 1 LSB、
  FFT ストレス（分散 150／アナモルフィック 1.8／エッジ 70／
  Edge Repeat off）max 0 LSB。
- 実行時間（この VM、実効 1.5 コア、**最適化前**）：デフォルト設定で
  1170×656 が約 3 秒。FFT の逆変換（ビン×チャンネル）が支配的。
  玉ボケ強調は 256 タップのギャザーが全体に掛かるため重い
  （1170×878・強調 150・半径 30 で約 26 秒。原典では GPU 機能）。

## 性能（CPU 最適化ラウンド、2026-11-28）

AE プラグインと YMM4 の CPU フォールバックが共有するコアを高速化した
（`coolblur_ffi` と `ae_l0` は無変更）。詳細・測定方法・却下した案は
[`PERF_REPORT.md`](PERF_REPORT.md)。

| 1920×1080、レンダーのみ（この VM） | 前 | 後 | 倍率 |
|---|---|---|---|
| デフォルト（4 ワーカー、test01 / test02） | 4.36 / 4.17 s | 0.45 / 0.48 s | 9.6× / 8.7× |
| デフォルト（1 ワーカー＝総 CPU 量） | 8.50 s | 0.94 s | 9.1× |
| uniform_fft_r60（4 ワーカー） | 1.81 / 1.92 s | 0.42 / 0.40 s | 4.3× / 4.8× |
| quality_high_no_edge_no_linear（4 ワーカー） | 6.77 / 6.89 s | 0.55 / 0.58 s | 12× |
| 玉ボケ強調 emphasis（4 ワーカー） | 15.6 / 16.4 s | 1.36 / 1.62 s | 10–11× |

目標機（i7-13700KF、24 スレッド）換算（VM 秒 ÷6 の目安）でデフォルトは
1 フレーム約 75–80 ms。新コアは最大 32 ワーカー＋レンダー単位の
ワーカープールで直列区間が無いため、4 vCPU の VM より目標機での伸びの
方が大きいはず（実機計測は未実施）。

主な変更：トラック内 FFT エンジン（上記「FFT エンジン」）、カーネル
スペクトルのタップ直接構築、ビンごとの逆変換・クロップ・蓄積の融合と
行／ビンの刈り込み、定数アルファの近道、同半径タップを束ねる融合
ギャザー（原典とビット一致）、sRGB デコードの格子 LUT・ブーストの
メモ化・逆ブーストと sRGB エンコードの 1 回の pow への融合、全画素
パスの並列化、ワーカー上限 8 → 32、レンダー単位のワーカープール。

精度（変更前のフロート参照に対し、許容 max |Δ| ≤ 0.02 かつ 1 % 超の
画素 < 0.1 %）：パリティ TOML 全 9 ケース × test01/test02、アルファ
ランプ、暗部合成画像、追加ストレスの計 44 レンダーすべて合格。実画像の
最大誤差 4.7e-6、RMSE ≤ 1.05e-7。ギャザー経路はビット一致。

ゲート（この VM で最終コミットに対して実施）：preview テスト 22/22、
`parity.py coolblur` 18/18 ビット一致、`check.sh`（8/16/32 bpc、
strict）15/15、`cargo test -p coolblur_ffi` 24/24（フィクスチャ
スイートは約 26 分 → 約 1 分）。

## YMM4 版

`crates/coolblur_ffi/`（C ABI cdylib）+ `ymm4/`（薄い C# プラグイン）で
YMM4 でも動く（Track 16 Spectral で確立した方式。詳細は
`ymm4/README.md` と `crates/coolblur_ffi/README.md`）。

パラメーターは AE 順の f64 スロットで渡す。ポイントは X, Y の
2 スロット（フレーム画素座標）に、色は R, G, B の 3 スロットに展開し、
AE パラメーター 24 個のうち Depth Layer（レイヤーパラメーター）は
スロットを持たないため、合計 30 スロット：

| スロット | 名前 | 単位 | 既定値 |
| --- | --- | --- | --- |
| 0 | Focus Mode | ポップアップ（1=Linear / 2=Radial / 3=Depth Map / 4=Uniform） | 1 |
| 1, 2 | Focus Center X, Y | フレーム px | フレーム中央 |
| 3 | Focus Width | px（0〜4000） | 200 |
| 4 | Feather | px（0〜2000） | 300 |
| 5 | Angle | 度（16.16 固定小数点にスナップ） | 0 |
| 6 | Invert | 0 / 1 | 0 |
| — | Depth Layer | **スロットなし** | — |
| 7 | Focus Distance | 0〜1 | 0.5 |
| 8 | Focus Range | 0〜1 | 0.1（f32 広げ値） |
| 9 | Depth Feather | 0〜1 | 0.2（f32 広げ値） |
| 10 | Max Radius | px（0〜400、スライダ 0〜100） | 20 |
| 11 | Bokeh Edge | %（−100〜100） | 0 |
| 12 | Highlight Boost | %（0〜100） | 30 |
| 13 | Highlight Threshold | 0.05〜1 | 0.8（f32 広げ値） |
| 14 | Bokeh Emphasis | %（0〜200） | 0 |
| 15 | Dispersion | スライダー値（−1000〜1000、内部 ×0.003） | 25 |
| 16 | Anamorphic Ratio | 0.5〜2 | 1 |
| 17 | Show Focus Map | 0 / 1 | 0 |
| 18 | Quality | ポップアップ（1=Fast / 2=Balanced / 3=High） | 2 |
| 19〜21 | Disperse Color 1 (Inner) | R, G, B（0〜1） | 1, 0, 0 |
| 22〜24 | Disperse Color 2 (Mid) | R, G, B（0〜1） | 0, 1, 0 |
| 25〜27 | Disperse Color 3 (Outer) | R, G, B（0〜1） | 0, 0, 1 |
| 28 | Edge Repeat | 0 / 1 | 1 |
| 29 | Linear Light | 0 / 1 | 1 |

検証（この VM で実施）：

- FFI テスト **23/23 通過＋1 件 ignore**（従来 20 件＝FFI 固有 5 件＋
  コアのテスト 15 件を取り込み、に GPU テスト 4 件を追加。GPU の
  1080p 実測テストは `#[ignore]` で、明示実行時に合格）：パリティフィクスチャ（test01・test02、パリティ TOML の
  全 9 ケース＝default / radial / uniform_fft_r60 /
  gather_small_dispersion / dispersion_anamorphic_edge / emphasis /
  show_map / quality_high_no_edge_no_linear / invert_angled_band）で
  ABI 出力が `effect::render` とビット一致（原寸、タイト＋パディング
  付きストライド。比較は premultiplied 形式：コアは出力アルファを
  自分で計算するため、不透明フィクスチャでも FFT ビン合成のアルファが
  1 から 1 ulp ずれ得て、straight 比較では見かけの色差になる）。
  BGRA8 は Max Radius 0 ＋ Linear Light off（恒等集合）でバイト往復が
  完全一致、float 経路とも一致。α=1/2 の premultiplied 往復もビット
  一致（比較対象はコア出力の premultiplied 化）。既定値補完（NULL・
  短い配列・余分な値・非有限値）とエラーコード 4 種も確認。
  フィクスチャスイートは原寸 54 レンダーで、この VM では約 26 分
  （コア自体が重い。玉ボケ強調ケースが支配的）。
- `cargo xwin build -p coolblur_ffi` で `coolblur_ffi.dll` を生成
  （GPU モード込みで 5,325,312 バイト、警告なし、エクスポート
  4 関数を確認。GPU 前は 303,616 バイト／3 関数）。
- C# は YMM4Lite 4.57.0.1 に対して **警告 0 / エラー 0** でビルドでき、
  `user\plugin\CoolBlurYmm4\` に `CoolBlurYmm4.dll` と
  `coolblur_ffi.dll` を配置済み。
- **YMM4 本体での表示・動作確認は未実施**（実機の Windows で要確認、
  リポジトリ全トラック共通）。特に Focus Mode のポップアップ表示名、
  Focus Center の % 指定の効き、アイテムがフレーム全体でない場合の
  母集団の違い、Depth Map モードが全面シャープになることは実機で
  初確認になる。
- AE 版との差：(1) **Depth Layer は運べない**。Focus Mode = Depth Map は
  AE 版で Depth Layer 未設定時と全く同じ（全面シャープ。コアの設計済み
  フォールバックで、プラグインのレガシー Render 経路も同じ
  `effect::render` 入口を使う）。(2) 母集団は YMM4 ではアイテムの
  フレーム（AE はレイヤー全体）。同じ画素同士なら出力はビット一致。
  (3) Focus Width / Feather / Max Radius は AE では `ds` で拡縮されるが、
  YMM4 では常時フル解像度のため無倍率（AE のフル解像度レンダーと一致）。
  (4) Angle は AE の 16.16 固定小数点グリッドへスナップしてから渡す。
  (5) 既定値の Focus Range / Depth Feather / Highlight Threshold は
  f32 広げ値（Track 67 の host_default）で、境界で狭めるとコアの
  f32 既定へ正確に戻る。テストでリテラルを固定済み。
  コアは premultiplied ネイティブ（最初の段で入力を乗算済み化し、
  全タップが被覆率込みの値だけを読む）ため、隠れた色が
  premultiplied 経由で漏れることは AE 版でも無い（halation と同じ型）。
  バッチ 1 の配置差は依存に `ae_l0` が増えること（コアの FFT が
  Track 13 の決定的 FFT を共有するため）だけで、`effect.rs` には
  一切手を入れていない。

## GPU モード（FFI のみ）

ユーザーの決定（2026-11-28：「近似などを用いて。1%くらいの誤差は
許容」）を受けて、FFI 層に wgpu コンピュート実装を追加した
（Track 82 と同型のハーネス）。CoolBlur の AE 時代の原典は GPU
実装であり、CPU の FFT 移植が迂回路だった。詳細な発動条件・
状態コード・実測値は FFI クレートの README「GPU モード」節が正。要点：

- **置き場所**：GPU 実装は `coolblur_ffi` の中だけ。AE プラグインは
  リンクしないため、AE パリティは従来どおり **18/18 bit-identical**
  （CPU 経路。GPU ブランチで再確認済み。初回実行では emphasis /
  test01 の aexlo レンダーが混雑下で 300 秒タイムアウトに触れ
  17/18＋1 件タイムアウト、再実行で 18/18）。プレビューテスト
  18/18、check.sh 7/7（aexlo バリアント）、C# ビルド警告 0 /
  エラー 0 も不変。
- **発動**：480×270 px 超のフレームで、非 CPU アダプタが遅延
  初期化で得られたときだけ。さらに実装済み構成に限る（Show
  Focus Map オフ、Depth Map モードでない、Bokeh Emphasis 0、
  実効半径 8 以上）。ソフトウェアアダプタ（llvmpipe）では自動
  発動しない。失敗（アダプタ無し・デバイスロスト等）は全て
  不可視に CPU へ落ち、そのプロセスは CPU に固定される。
  無効化は環境変数 `ONMK_COOLBLUR_NO_GPU`。状態は追加
  エクスポート `onmk_coolblur_gpu_status` で照会できる
  （ABI 版は 1 のまま）。
- **誤差の実測**（受け入れ基準＝CPU 比 max |Δ| ≤ フルスケールの
  1 %）：llvmpipe で 1080p 既定 max **0.0365 LSB**（test01）／
  0.0306 LSB（test02）、振り切り（Uniform・半径 60）max
  0.0046 / 0.0110 LSB。フィクスチャ寸法でも最大 0.0136 LSB。
  最悪でも基準の約 1/70。
- **バックエンドは Vulkan のみ**：wgpu-hal 30 の DX12 はこの
  ワークスペースの依存グラフで `windows` クレートの版衝突により
  コンパイルできないため見送り（対象 GPU は全て Vulkan
  ドライバを持つ）。DLL は 303,616 B → 5,325,312 B に太る。
- **速度は実機未検証**：この VM に物理 GPU は無く、llvmpipe の
  時間は速度の根拠にしていない。机上推定は既定 1080p で
  約 60〜120 ms（RTX 3060、CPU 比で約 20 倍）。

## 未確認（GPU モード）

- GPU モードの実機確認（ユーザーの RTX 3060）：(a) アダプタが
  拾われ `onmk_coolblur_gpu_status` が 1 を返すこと、(b) 1080p
  既定の実速度（推定 60〜120 ms）、(c) YMM4 本体内での GPU
  経路の動作、(d) デバイスロスト時にそのフレームが CPU で
  描き直される経路。
