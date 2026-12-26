# Track 65: Sa_repeat（リピート）

レイヤーを Copies 回複製し、コピーごとにオフセット・回転・スケールを
アンカー中心に累積適用、不透明度を Start→End でランプさせる
リピーター。自作プラグイン Sa_repeat（Sabia_effects パック、After
Effects C++）の移植で、正は `Sa_repeatMath.h`（262行）＋
`Sa_repeat.cpp` の描画部・矩形計算。

## 仕様

| 項目 | 値 |
| --- | --- |
| 表示名 | `Sa_repeat` |
| カテゴリ | `ONMK` |
| マッチ名 | `ONMK Sa_repeat` |
| パラメータ | 10（原典の UI 順そのまま） |
| 入力 | 1（追加レイヤー・複数時刻とも不要） |
| チェックアウト拡大 | 辺ごとに非対称：逆変換の和集合の到達分（辺ごと最大 4000 px）＋バイリニア用 1 px |

パラメータ（原典 UI 順）：Copies（整数 1..256、スライダ 1..64、既定
5）、Offset X / Y（±30000 px、スライダ ±500、既定 60 / 0）、Rotation
（角度、既定 0°）、Scale（0..1000 %、スライダ 0..200、既定 100 %）、
Anchor（ポイント、既定はレイヤー中心 50 % / 50 %）、Start Opacity /
End Opacity（0..100 %、既定 100）、Stacking（ポップアップ：Copies
Behind / Copies In Front、既定 Copies Behind）、Sampling
（ポップアップ：Nearest / Bilinear、既定 Bilinear）。

命名について：原典の `Sa_repeat_Names.h` はカテゴリ `Sabiasagi` /
マッチ名 `Sabiasagi Sa_repeat` だが、バッチ2の統一規則（ブリーフの
指示、Track 62 contour・63 pixelcomp・64 relief と同じ扱い）で
ONMK に揃えた。表示名 `Sa_repeat` は原典どおり（原典自身が
「サフィックスなしの新規エフェクト」と明記）。

ブリーフとの差異：なし。パラメータ・既定値・矩形計算・det 閾値とも
原典ソースがブリーフと一致していた。

## パイプライン

1. **スタック構築**（フレームに1回）：基本アフィン
   `M(p) = L·(p − anchor) + anchor + offset`（L = Rotation × Scale）
   の累乗 M^k とその逆行列を最大256個まで蓄積する。閉形式は使わない
   （非一様スケールでは L^k に良い閉形式がないため。なお AE パラメータ
   の Scale は一様なので本トラックでは scale_x = scale_y）。|det| <
   1e-6 のコピーは描画対象から落とす（op = 0）：逆変換誤差は
   約 9e-5/s px（s は一様スケール）で、閾値は往復誤差を 1/4 px 以下に
   保つ位置に原典が置いたもの。そのまま引き継いだ。
2. **描画は gather 型**：前方スタンプ（scatter）ではなく、各出力画素が
   コピースタックを front-to-back に歩き、自分を逆変換して入力を引く。
   合成はプリマルチプライ済み "under" 演算で、不透明度が飽和
   （α ≥ 0.999）した画素はその場で打ち切る。不透明な素材では大半の
   画素が1〜2サンプルで終わる。サンプリングは外側透明（Nearest は
   floor、Bilinear はタップ中心に −0.5）。外側をエッジクランプすると
   コピーの縁に筋が残るため、原典どおり透明で扱う。
3. **入力は1回だけチェックアウト**する。全コピーの逆変換で出力要求
   矩形を引いた和集合まで入力要求を広げる（辺ごと最大 4000 px、
   バイリニア用に +1 px）。複数時刻チェックアウトもコピーごとの
   再チェックアウトも要らない。

## kit 拡張：非対称マージン

kit の checkout は対称マージン（上下左右同一）前提だった。本トラックの
入力拡大は辺ごとに違う（+60 px オフセット × 5 コピーなら左に 240 px、
右は 0）ため、kit に加算的に拡張した：

- `geometry::EdgeMargins { left, top, right, bottom }` と
  `Rect::grown_edges`（負値は 0 扱い、`grown` と同じ飽和演算）。
  `grown_edges(EdgeMargins::symmetric(mx, my)) == grown(mx, my)` を
  幾何テストで固定。
- `ae::pre_render_with_edge_margins`：対称版と同じ checkout 本体
  （`pre_render_checkout_grown` に共通化、算術は不変）に、辺ごとの
  成長矩形を渡す。結果矩形の規則も対称版と同じ（result =
  チェックアウトされた入力 ∩ 要求、max = 入力の max）。
- 既存呼び出し側が不変であることの証明：kit テスト 54/54 に加え、
  対称マージンの既存トラック Track 64 relief を本ブランチで
  再ビルドし、パリティ 44/44 ビット一致を再確認した。

原典との矩形の差異（意図的・ブリーフ承認済み）：原典は result_rect を
「入力 result_rect の前方変換 AABB ∩ 要求」で返し、max_result_rect も
前方到達分だけ広げる。本移植は kit の規則（result = 入力 ∩ 要求）に従う。
copy 0 が恒等変換なので AABB は常に入力矩形を含み、要求がレイヤー範囲
内に収まる通常ケースでは両者は一致する。要求がレイヤー外まで及ぶ場合に
原典ははみ出し部へもコピーを描けるが、ブリーフの「出力は広がらない」
方針どおり本移植では描かない。

ホスト変換は原典の `sa_read_params` どおり：Offset X は X の、Offset Y
は Y のダウンスケール係数を掛ける。Anchor はポイントパラメータで
現在のバッファ座標で届くためスケールしない（すると二重に数える）。

精度：原典は f32、本移植は f64。回転の sin/cos は ae_detmath 経由
なので、ネイティブプレビューと Windows .aex はビット一致する。
原典との差はサンプル位置の 1e-5 px 級のずれのみ（下記クロスチェック
参照）。

## 検証

- プレビューテスト：`cargo test --release -p repeat_preview` → 26/26
  合格（effect テスト 23 + プレビューのパーステスト 3）。原典
  `test/test_math.cpp` の全セクション（[1] copy 0 = 恒等、[2] 逆変換の
  往復誤差、[3] M^k の連鎖一致、[4] 純平行移動、[5] アンカー不動点、
  [6] Scale 0 の脱落、[7] Copies クランプ、[8] bounds、[9][9b][9c]
  over/under 合成、[9d] 極端な Scale での bounds 有限性、[10] 決定性）
  を移植したものに加え、レンダレベルのテスト（Copies 1 の逐語コピー、
  不透明素材での既定値 = 恒等、Stacking とオフセットの既知配置、
  不透明度ランプの閉形式合成、領域 = 全体の切り取り＋原点シフト、
  ワーカー不変性、マージンの方向・上限）を含む。
- ビルド：`scripts/cloud/build.sh repeat` → `dist/Sa_repeat.aex`
  （296,960 バイト、sha256
  f460dd667ea45b575b8896242f3537a18ece36b57aaec799b17126d6d7e7927e、
  警告なし）。
- パリティ：`scripts/cloud/parity.py repeat` → **28/28 一致**
  （14 ケース × 2 画像、ビット一致）。標準画像は完全不透明で、
  Copies Behind + Start 100 では copy 0 がスタック全体を隠すため、
  変換経路を踏むケースは Copies In Front か Start Opacity < 100 で
  設計した（spiral_front、shrink_fade、deep_stack、anchor_corner
  = ポイントパラメータの `[x, y]` 配列記法を含む）。
- チェック：`scripts/cloud/check.sh dist/Sa_repeat.aex` →
  **7 passed**（depth 8/16/32 パターン＋テスト画像4種）。
  ポイズンピクセルの指摘なし。
- クロスチェック：独立した f32 転写（`local/xcheck/repeat_ref.py`、
  原典の f32 算術の再現）と 2 入力 × 10 ケースで比較。合成画像
  （グラデ＋アルファ穴＋半透明帯）と anime_pit、ケースは defaults /
  spiral_front / rotate_behind_fade / nearest_front / shrink_deep /
  grow_front / anchor_corner / scale0 / neg_offset_front / deep256。
  Bilinear の全ケースは最大 1 LSB・平均 0.0002 以下（f32/f64 の
  丸め差の範囲）。唯一の例外は pit の nearest_front で最大 62 LSB
  （74 px = 全画素の 0.01%、うち 19 px が 4 LSB 超）：Nearest は
  補間を持たないため、テクセル境界付近では f32/f64 のサンプル位置差
  （1e-5 px 級）が floor の選択を反転させ隣のテクセルを拾う境界
  クラスで、算術起因であり実装差ではない。
- 実行時間：ネイティブプレビュー既定値で 1170×658 が約 0.02 秒
  （不透明素材では copy 0 で早期終了）。全コピーが効く設定
  （Copies 64・不透明度 50 %・1920×1080）で約 2 秒（この VM、
  共有 1.5 CPU）。
- レンダ：`~/workspace/your_files/showcase/out/65_repeat_{A,B,video,
  pit,yak}.png`（アーカイブ `outputs/56_repeat/` にもコピー）。
  5 枚とも入力とビット一致——既定値（Copies Behind・不透明度
  100→100）では copy 0 が全面を覆うため、不透明な静止画では
  恒等になるのが原典どおりの挙動。見た目の確認はクロスチェックの
  spiral_front（pit、回転 24°・スケール 90 %・12 コピーの渦巻き）と
  アルファ合成画像での既定値レンダ（透明な穴から +60 px のコピーが
  覗く）で行い、意図どおり。
- AE 本体での実動は未検証（このリポジトリの全トラック共通）。

## YMM4 版

`crates/repeat_ffi/`（C ABI cdylib）+ `ymm4/`（薄い C# プラグイン）で
YMM4 でも動く（Track 16 Spectral で確立した方式。詳細は
`ymm4/README.md` と `crates/repeat_ffi/README.md`）。

パラメータは AE 順の f64 スロットで渡す。ポイント（Anchor）は X, Y の
2 スロットに展開するので、AE パラメータ 10 個に対してスロットは 11 個：

| スロット | 名前 | 単位 | 既定値 |
| --- | --- | --- | --- |
| 0 | Copies | 個（1〜256） | 5 |
| 1 | Offset X | px | 60 |
| 2 | Offset Y | px | 0 |
| 3 | Rotation | 度 | 0 |
| 4 | Scale | % | 100 |
| 5 | Anchor X | フレーム画素 | フレーム幅 / 2 |
| 6 | Anchor Y | フレーム画素 | フレーム高さ / 2 |
| 7 | Start Opacity | % | 100 |
| 8 | End Opacity | % | 100 |
| 9 | Stacking | ポップアップ値（1 = Copies Behind、2 = Copies In Front） | 1 |
| 10 | Sampling | ポップアップ値（1 = Nearest、2 = Bilinear） | 2 |

検証（2026-11-27、この VM で実施）：

- FFI テスト **28/28 通過**（うち FFI 固有 5 件、残りはコアのテスト）：
  パリティフィクスチャ（test01/test02、パリティ TOML と同じ 14 ケース）で
  ABI 出力が `effect::render` とビット一致（タイト＋パディング付き
  ストライド）。比較は premultiplied 空間（Repeat の出力 α はコピー
  スタックの累積カバレッジとして自分で計算するため）。BGRA8 は
  Copies 1（恒等パラメータ）でバイト往復が完全一致、float 経路とも
  一致。α=1/2 の premultiplied 往復もビット一致。既定値補完
  （NULL・短い配列・余分な値）とエラーコード 4 種も確認。
- `cargo xwin build -p repeat_ffi` で `repeat_ffi.dll` を生成（警告なし、
  エクスポート 3 関数を確認）。
- C# は YMM4Lite 4.57.0.1 に対して **警告 0 / エラー 0** でビルドでき、
  `user\plugin\RepeatYmm4\` に `RepeatYmm4.dll` と `repeat_ffi.dll` を配置済み。
- **YMM4 本体での表示・動作確認は未実施**（実機の Windows で要確認、
  リポジトリ全トラック共通）。
- AE 版との差：Offset X / Y のダウンスケール倍率（`ds`）は無し（常時
  フル解像度＝AE の `ds = 1` 相当）。コピーの配置はフレーム左上が原点
  （AE 版はレイヤー座標固定なので、トリミング時は配置がずれる）。
  Anchor は YMM4 ではフレーム寸法に対する割合（%）で指定し、既定は
  フレーム中心（AE の 50 % / 50 % と同じ）。本トラックの kit 拡張である
  辺ごとの非対称チェックアウトマージンは AE の入力要求の仕組みであり、
  フルフレーム描画の算術には参加しないため ABI には現れない（FFI が
  `effect::render` をそのまま呼ぶことで検証済み）。Copies は ABI では
  f64 で受けて 0 方向へ切り捨ててからクランプする（AE 境界は整数
  スライダー）。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、Intel Xeon 2.3 GHz（Linux の仮想マシン）の 4 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。出力は全パターンで旧版とバイト単位で同じ（BGRA8 と RGBA32F の計 7 入力で確認）。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 31.01 | 0.67 | 0.47 | **66.40×** |
| Rot=10,Scale=90,Behind,Nearest | 32.07 | 0.71 | 0.51 | **63.33×** |
| Rot=10,Scale=90,Behind,Bilinear | 31.02 | 0.67 | 0.49 | **63.96×** |
| Rot=10,Scale=90,InFront,Nearest | 51.57 | 7.14 | 1.90 | **27.08×** |
| Rot=10,Scale=90,InFront,Bilinear | 57.37 | 9.29 | 4.73 | **12.14×** |
| Stacking=InFront | 32.43 | 1.06 | 0.73 | **44.38×** |
| Sampling=Nearest | 30.94 | 0.68 | 0.50 | **61.63×** |
| Copies=1 | 31.33 | 0.68 | 0.47 | **66.42×** |
| Copies=64 | 31.03 | 0.72 | 0.50 | **62.42×** |
| OffsetX=0.5 | 31.04 | 0.66 | 0.46 | **68.08×** |
| Opacity 100->0 | 29.58 | 0.70 | 0.47 | **62.97×** |
| Copies=64,Rot=5,Scale=97,Opacity 100->0 | 29.20 | 0.64 | 0.46 | **63.38×** |
<!-- speed:end -->
