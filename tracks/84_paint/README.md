# Track 84 — Sa_paint（画家風ストローク画法の統合）

SIGGRAPH／SIGGRAPH Asia の画家風レンダリング論文群を、1つのプラグインに
Mode 切替で統合したもの。承認済み Python プロトタイプ
（`siggraph_trawl.py` の Painterly と `painterly_successors.py` の後継5系統）
を移植し、既定値では各プロトタイプの見た目を再現する。

| 項目 | 値 |
| --- | --- |
| 表示名 | `Sa_paint` |
| カテゴリ | `ONMK` |
| マッチ名 | `ONMK Sa_paint` |
| パラメータ | 7（下表） |
| 入力チェックアウト | レイヤー全体（`1 << 20` px マージン） |

| # | パラメータ | 型 | 既定値 | 備考 |
| --- | --- | --- | --- | --- |
| 1 | Stroke Scale | float | 1.0 | ストローク半径・間隔の倍率（1.0 = プロトタイプの半径） |
| 2 | Detail | float | 1.0 | 誤差しきい値の割り算（大きいほど密に描く） |
| 3 | Mix | percent | 100 | 描画結果と入力のブレンド |
| 4 | Relief | float | 1.0 | Paint Texture のインパスト強度 |
| 5 | Swirl | float | 1.0 | Van Gogh の渦の強さ（回転振幅 0.85 rad の倍率） |
| 6 | Seed | int | 0 | ストローク配置 PRNG のシードずらし |
| 7 | Mode | popup | 1 = Painterly | 末尾配置（Track 81 の前例） |

全パラメータの既定値は f32 で正確に表せる（1.0 / 100 / 0）ため、
Track 67 型の f32 既定値ワイドニングは発生せず、プレビュー側の
`host_default` モデルは不要。

## モードと出典

| Mode | 手法 | 出典 |
| --- | --- | --- |
| 1 Painterly | 多層カーブストローク（太→細、誤差駆動配置、勾配直交トレース） | Hertzmann, "Painterly Rendering with Curved Brush Strokes of Multiple Sizes", SIGGRAPH 1998 |
| 2 Paint Texture | Painterly のストローク列から高さ場を積み、Blinn 型シェーディングでインパストの凹凸を付ける | Hertzmann, "Fast Paint Texture", NPAR 2002 |
| 3 Moments | 色モーメントの固有方向に合わせた楕円ストローク2パス | Shiraishi & Yamaguchi, "An Algorithm for Automatic Painterly Rendering Based on Local Source Image Approximation", NPAR 2000 |
| 4 Artistic Vision | 領域モザイク＋メディア軸（距離変換のリッジ→細線化）のハッチング | Gooch, Reinhard, Shirley ら, "Artistic Vision: Painterly Rendering Using Image Processing Techniques", NPAR 2002 |
| 5 Impressionism | テンソル方向の直線ダブ＋色イコライゼーション | Hays & Essa, "Image and Video Based Painterly Animation", NPAR 2004 のスタイルプリセット |
| 6 Pointillism | 彩度リフトした点描2層 | 同上 |
| 7 Van Gogh | ノイズ渦で回した方向場に沿う曲線ストローク2層 | 同上 |
| 8 Composition | 階層領域分割（細分化→凝集マージ）＋クラス別ブラシ、領域マスクでクリップ | Lindemeier, Spicker & Deussen, "Hierarchical Abstraction and Stroke Rendering", NPAR / JCGT 2016 |

## プロトタイプからの簡略化・相違

- 乱数：numpy の PCG64 は再現せず、リポジトリ慣例のシード付き
  SplitMix64 に置換した（ストリーム種別ごとに種を分け、Seed でずらす）。
  ストローク配置そのものが変わるため、プロトタイプとのピクセル RMSE は
  配置ノイズ水準になる（下記）。見た目の統計量（平均・標準偏差）は
  全モードでプロトタイプと一致する。
- 描画プリミティブ：PIL のアンチエイリアスなし塗りを、ピクセル中心
  カバレッジのカプセル／円盤／凸四角形で近似。ストローク縁は Python 版と
  ±1 px 程度ずれ得る。キャンバスはプロトタイプ同様 u8 量子化ステップで
  保持し、誤差マップも量子化済みキャンバスから読む（見た目の粒立ちを保つ）。
- Artistic Vision：メディア軸の開始点は Python 版が集合の反復順
  （非決定的）だったため、（近傍数, y, x）の最小点に決定的化した。
  見た目への影響はない。距離変換は Meijster の分離型 EDT で厳密。
  全前景マスクでは scipy の慣例に倣い列距離にフォールバックする。
- Composition：参照ブラーは半径ごとにキャッシュする（プロトタイプは
  領域ごとに再計算していたが結果は同一）。ステップ数の式
  `int(2.2R / (0.55R))` は f64 のまま評価し、半径依存の 3/4 の揺れまで
  プロトタイプ通り再現する。
- テンソル場：Hays & Essa の RBF 方向収集は、等価な構造テンソルの
  ガウス平滑化で置き換えた（プロトタイプ自身の簡略化を継承）。
- 処理はプリマルチプライ空間で行い、入力アルファを保存する
  （プロトタイプは不透明前提）。

## 検証

- ユニットテスト（`paint_preview` 経由）: 21/21
  （既定値 = プロトタイプ定数、サニタイズ、numpy 互換の百分位・勾配・
  反射インデックス、EDT とブルートフォースの一致、細線化、分割、
  Mix 0 = 恒等、全モードの変化量・決定性・Seed 感度・ワーカー不変性・
  部分レンダー = 全体クロップ、アルファ保存）
- パリティ（preview vs aexlo、両テスト画像）: 20/20 完全一致
  （全8モード既定値 + Painterly の Stroke Scale 2 + Van Gogh の Swirl 2）
- aexlo チェック: 7/7 PASS

### プロトタイプとの見た目一致（anime_pit、長辺1000 px、既定値）

| Mode | RMSE | 平均（Rust / Python） | 標準偏差（Rust / Python） |
| --- | --- | --- | --- |
| Painterly | 0.0672 | 0.733 / 0.735 | 0.238 / 0.241 |
| Paint Texture | 0.1476 | 0.617 / 0.615 | 0.220 / 0.220 |
| Moments | 0.0676 | 0.733 / 0.732 | 0.242 / 0.241 |
| Artistic Vision | 0.0534 | 0.842 / 0.853 | 0.156 / 0.141 |
| Impressionism | 0.0576 | 0.734 / 0.733 | 0.210 / 0.211 |
| Pointillism | 0.0841 | 0.733 / 0.734 | 0.248 / 0.249 |
| Van Gogh | 0.0682 | 0.729 / 0.729 | 0.234 / 0.235 |
| Composition | 0.0156 | 0.735 / 0.735 | 0.234 / 0.234 |

RMSE はストローク配置の乱数差によるもので、決定性のある
Composition が最も小さい。Paint Texture が最大なのは、高さ場の
グレイン（ガウス乱数場）自体が乱数列依存で、凹凸シェーディングが
全面に効くため。統計量は全モードで一致しており、見た目の系統は
プロトタイプ通り。

## 性能（1920×1080、プレビュー実測、この VM、プロセス CPU 時間）

| Mode | CPU 秒/フレーム |
| --- | --- |
| Painterly | 5.3 |
| Paint Texture | 9.8 |
| Moments | 3.4 |
| Artistic Vision | 2.5 |
| Impressionism | 4.7 |
| Pointillism | 1.4 |
| Van Gogh | 13.3（高速化前 56.8） |
| Composition | 10.5 |

YMM4 版向けの高速化（2026-12-23、bit-exact）：ストロークの塗りを横帯ごとの並列にし
（`raster.rs`）、領域分割を画素から「同じ色の横の並び」単位に変え（`segment.rs`）、
ぼかしを `ae_plugin_kit::separable` に置き換え、筆の向きと色は筆が通る点だけ計算する。旧版との比較 103 通り
（画像・設定・アルファ・スレッド数）で差は 0。上の表は、それ以前の値。

Van Gogh の高速化（2026-11-28、bit-exact）：当初は σ = 16·scale の
テンソル平滑化が支配的と見られていたが、ステージ別 CPU 実測では
stroke ループが 45.6 / 57.8 秒（79%）を占め、その大半は
`draw_capsule` がポリライン全体の union ボックス内の全画素に
全セグメントの距離テストを行っていたことだった。反復を
セグメントごとのサブボックス（bbox + radius）に変えると
塗布画素集合は数学的に同一になるため、出力は全モード・
全ケースでビット一致のまま Van Gogh 既定が 56.8 → 13.3 CPU 秒
（約 4.3×、Swirl 2 も 57.1 → 13.2）。残る最大ステージは
テンソル平滑化（約 5.4 CPU 秒）。方向場を摂動させる近似
（テンソル／swirl の低解像度化）は、硬い輪郭でのストローク
被覆反転により最大誤差が予算（1% FS）を大きく超えたため
実測のうえ不採用とした（詳細は perf_programme_log.md）。

## YMM4

Spectral パターンの移植がある：`crates/paint_ffi`（この同じ
`effect.rs` を包む C ABI cdylib）と `ymm4/` の薄い C# プラグイン
（アセンブリ／フォルダ `SaPaintYmm4`、表示名 `Sa_paint`）。
スロット写像：AE パラメータ 7 個を AE 順に f64 で並べた **7 スロット**
（色パラメータが無いため展開なし、`onmk_paint_param_count` = 7）。
変換は AE 境界（プラグイン lib.rs の `settings()`）の鏡写し：
Mix は f32 で ÷100、Seed は整数化、Mode は 1 始まりの
ポップアップ値。既定値は全て f32 で正確（1.0 / 100 / 0）なため
ワイドニング問題は無く、既定スロット → `Settings::default()` の
往復一致をテストで固定している。

時間・状態の要素は無い：ストローク配置は Seed から決まる
決定論的な SplitMix64 列で、コアは (画像, パラメータ) の純粋関数。
そのため標準のステートレス ABI がそのまま使える（フレーム番号
スロットなし）。AE との仕様差もほぼ無い：このエフェクトには
`ds`（ダウンスケール係数）自体が存在せず、コアはバッファ寸法から
画素スケールを導くため、YMM4 のフレームは同寸法の AE フレームと
同じ絵になる。詳細は FFI の README を参照。

検証（この VM）：FFI テスト **22/22 パス**
（`cargo test --release -p paint_ffi`。従来表記の 26/26 は
実数 22 の誤記だったため 2026-11-28 に訂正。
フィクスチャ検証はパリティ TOML と同じ全 10 ケース
＝ 全 8 モード既定値 + Painterly の Stroke Scale 2 + Van Gogh の
Swirl 2 を test01/test02 で、タイト＋パディング付きストライド、
premultiplied 空間でコア `effect::render` とビット一致）。
フィクスチャは 1080p では全ケース 3 回レンダーが現実的でない
（Van Gogh は高速化前 ≈57 CPU 秒/フレーム）ため、fieldline の前例に倣い
4×4 ボックス平均の **480×270** に縮小した（1080p の
AE ↔ プレビュー パリティ自体は上記の通り 20/20 固定済み）。
`cargo xwin build` で `paint_ffi.dll`（428,032 B、エクスポート
確認済み、警告なし）を生成。C# プラグインは YMM4Lite 4.57.0.1 に
対して **警告 0 / エラー 0** でビルドでき（ローカル NuGet ソース
復元）、両 DLL が `user/plugin/SaPaintYmm4/` に配置された。

## 未確認

- After Effects 実機での動作は未検証（リポジトリ共通）。
  ローカル検証（ユニットテスト／パリティ／aexlo）は AE 実機の
  代わりにはならない。
- YMM4 本体での表示・動作確認は未実施：移植はビルドと配置まで
  完了しているが、実際に YMM4 内で動かす確認はユーザーの
  Windows 機でしかできない（全ロールアウトトラック共通）。
  実機での初回確認ポイント：Mode ポップアップ 8 種の表示名、
  Seed スライダーの丸め、Van Gogh モードの実時間
  （1080p で約 13 CPU 秒級、高速化後）。
