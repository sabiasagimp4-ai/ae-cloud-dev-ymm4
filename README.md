# ae-cloud-dev-ymm4

ゆっくりMovieMaker4（YMM4）向け映像エフェクトプラグイン集です。
描画の実体は Rust で書かれたエフェクトコアで、C# プラグインが
ネイティブ DLL（C ABI）をプロセス内で直接呼びます。

収録プラグインは 44 本です。各プラグインの詳細は
`tracks/<トラック>/ymm4/README.md` を参照してください。
書き直し前と後の速度は、全エフェクト・全パラメータパターンを
[docs/speed.md](docs/speed.md) に載せています。

## 適用例

同じ写真（1920×1080）に各エフェクトを適用した例を、
下のプラグイン一覧に1本ずつ載せています。各画像は
パラメータ違いの3パターンを横に並べたもので、効果が
分かるよう原則として強めにかけています。

![元画像](docs/images/original.jpg)

## 入手方法

ビルド済みパッケージは
[Releases](https://github.com/sabiasagimp4-ai/ae-cloud-dev-ymm4/releases)
からダウンロードできます（`YMM4_effects_v1.2.2.zip`）。
zip を展開し、YMM4 を閉じてから、使いたい `.ymme` をダブルクリックして
画面の案内に従ってください。YMM4 を開くと、映像エフェクトの「加工」に出ます。
（`.ymme` をフォルダへ置くだけでは入りません。）

## 対応環境

- v1.2.2 は .NET 11 で動く YMM4（v4.58 以降）用です。それより古い YMM4 では
  読み込めません。YMM4 の画面での動作はまだ確認していません。
- Windows x64。

## プラグイン一覧

### Color Kuwahara

各画素の色相で窓サイズを決めるKuwaharaフィルターで、色ごとに違うサイズで平滑化してペイント調にします。窓の形（Square／Circle／Anisotropic）も選べます。

![Color Kuwahara](docs/images/effects/04_color_kuwahara.jpg)

ソース: [`tracks/04_color_kuwahara`](tracks/04_color_kuwahara/)

### Channel Kuwahara

色空間の3チャンネル（R・G・B／Y・Cb・Cr／L・a・b）をそれぞれ別のサイズでKuwaharaフィルターにかけて合成し直します。

![Channel Kuwahara](docs/images/effects/05_channel_kuwahara.jpg)

ソース: [`tracks/05_channel_kuwahara`](tracks/05_channel_kuwahara/)

### Vector Warp

画像をポスタリゼーションし、全領域をベクターパスへトレースして描き戻します。パンク・膨張やデシメート、パス演算子群（結合・トリミング・オフセット・リピーター・角丸・旋回・ウィグル・ジグザグ・乱流・極座標）で変形できます。

![Vector Warp](docs/images/effects/06_vector_warp.jpg)

ソース: [`tracks/06_vector_warp`](tracks/06_vector_warp/)

### Sa_svdrank

画像を行列とみなして特異値分解し、上位の特異値だけで描き戻す低ランク近似エフェクトです。Rankを下げるほど大まかな成分だけが残ります。

![Sa_svdrank](docs/images/effects/07_sa_svdrank.jpg)

ソース: [`tracks/07_sa_svdrank`](tracks/07_sa_svdrank/)

### Sa_inshou

筆触分割のエフェクトで、色をパレットで混ぜずに短い筆の跡を並べて置き、見る人の目の中で色が混ざるようにします。

![Sa_inshou](docs/images/effects/08_sa_inshou.jpg)

ソース: [`tracks/08_sa_inshou`](tracks/08_sa_inshou/)

### Sa_saido

彩度だけを変えるエフェクトで、どの色空間で彩度を変えるかを25種類から選べます。同じ彩度でも色空間によって明るさの保ち方が変わります。

![Sa_saido](docs/images/effects/09_sa_saido.jpg)

ソース: [`tracks/09_sa_saido`](tracks/09_sa_saido/)

### Line Integral Convolution

レイヤー自身の輪郭の流れに沿ってノイズまたは画像を畳み込むLIC（Line Integral Convolution）です。R・G・Bでカーネル長を変えるため、筋に色のにじみが出ます。

![Line Integral Convolution](docs/images/effects/12_lic.jpg)

ソース: [`tracks/12_lic`](tracks/12_lic/)

### L0 Gradient Minimization

L0勾配最小化でR・G・Bを別々のλ（Lambda）で平らにするフィルターです。小さな勾配を取り除き、大きな輪郭を残して平坦化します。

![L0 Gradient Minimization](docs/images/effects/13_l0_gradient.jpg)

ソース: [`tracks/13_l0_gradient`](tracks/13_l0_gradient/)

### Anamorphic

アナモルフィックレンズの横方向ストリークと縦長ボケグローを再現します。Thresholdで光らせる明るさを選び、StreakとBokehの強さを別々に調整できます。

![Anamorphic](docs/images/effects/15_anamorphic.jpg)

ソース: [`tracks/15_anamorphic`](tracks/15_anamorphic/)

### Spectral

波長ごとに倍率を変える横色収差（倍率色収差）で、中心から離れるほど色ずれが大きくなります。Dispersionで強さ、Center X／Yで中心位置を調整します。

![Spectral](docs/images/effects/16_spectral.jpg)

ソース: [`tracks/16_spectral`](tracks/16_spectral/)

### Astigmatism

非点収差レンズのサジタル／メリディオナル焦点分離を再現します。フレームを中心の周りに極座標へ展開し、半径方向と角度方向の2つのブラーを焦点リングの内側／外側で切り替えます。

![Astigmatism](docs/images/effects/17_astigmatism.jpg)

ソース: [`tracks/17_astigmatism`](tracks/17_astigmatism/)

### Petzval

Petzval型レンズの像面湾曲による周辺デフォーカスと、接線方向ブラーによるスワールを再現します。中心からの距離でブラーを補間し、周辺ほど角度方向のぼけが強くなります。

![Petzval](docs/images/effects/19_petzval.jpg)

ソース: [`tracks/19_petzval`](tracks/19_petzval/)

### StringArt

ピン間に糸を張り続け、糸の密度で画像を描く計算機ストリングアートです。ピンの配置はFull Frame（フレーム周）とCircle（円周）から選べます。

![StringArt](docs/images/effects/26_stringart.jpg)

ソース: [`tracks/26_stringart`](tracks/26_stringart/)

### Abstraction

反復バイラテラルで平坦化し、チャンネルごとにずらしたソフト量子化で階調をバンド化し、DoGの暗線を乗算合成するカートゥーン化フィルターです。

![Abstraction](docs/images/effects/27_abstraction.jpg)

ソース: [`tracks/27_abstraction`](tracks/27_abstraction/)

### PowerBlur

リニア光のパワー平均ブラーで、各チャンネルをp乗して円盤平均し、1/p乗で戻します。Exponentが正だと明部がにじみ、負だと暗部がインクのように広がります。

![PowerBlur](docs/images/effects/28_powerblur.jpg)

ソース: [`tracks/28_powerblur`](tracks/28_powerblur/)

### Stippling

重み付きボロノイ点描。暗さに比例した密度で点を撒いてLloyd緩和で整え、点の半径を局所的な暗さで育て、輪郭にはエッジ点を沿わせて白紙に黒インクで描く。

![Stippling](docs/images/effects/29_stippling.jpg)

ソース: [`tracks/29_stippling`](tracks/29_stippling/)

### SketchLines

DrawingBotV3 Sketch Lines PFMによる手描き風スケッチ線。画像の暗さを貪欲に被覆する線を白地に黒インクで描く。

![SketchLines](docs/images/effects/30_sketchlines.jpg)

ソース: [`tracks/30_sketchlines`](tracks/30_sketchlines/)

### CentroidBlur

各画素のサンプリング位置を周辺の明るさの重心へ引き寄せるワープ。画面の縁は固定され、引き寄せは小さな上限付きステップの反復で蓄積する。

![CentroidBlur](docs/images/effects/31_centroidblur.jpg)

ソース: [`tracks/31_centroidblur`](tracks/31_centroidblur/)

### AoHue

線画・輪郭が密な場所ほど、その場所の色のOKLabクロマを持ち上げるイラスト的擬似AO。Output Modeで線画マスク自体の表示にも切り替えられる。

![AoHue](docs/images/effects/32_aohue.jpg)

ソース: [`tracks/32_aohue`](tracks/32_aohue/)

### Sa_crosschroma

勾配追従クロスチャンネル変位。あるチャンネルの勾配に沿って別チャンネルをずらす、作者自身のYMM4エフェクトSa_crosschromaのHLSL実装が原典。

![Sa_crosschroma](docs/images/effects/33_crosschroma.jpg)

ソース: [`tracks/33_crosschroma`](tracks/33_crosschroma/)

### Sa_displacedge

輪郭を液体ガラスのように屈折させる。OKLab-LのScharrエッジ場を流れに変え、変位先を分光スイープで再サンプルし、稜線に虹色グリントを乗せる。原典は作者自身のYMM4エフェクトSa_displacedge。

![Sa_displacedge](docs/images/effects/34_displaceedge.jpg)

ソース: [`tracks/34_displaceedge`](tracks/34_displaceedge/)

### Sa_voronize

ボロノイセルモザイク。各セルはサイト位置でサンプルした色で塗られ、サイト配置はジッタ付き一様グリッド、または輝度・彩度・色相・エッジの密度マップに従う適応散布にできる。

![Sa_voronize](docs/images/effects/35_voronize.jpg)

ソース: [`tracks/35_voronize`](tracks/35_voronize/)

### CoolBlur

スペクトル分散レンズブラー。R・G・Bを3つの異なる半径でぼかすため、合焦面から外れた領域が実レンズのように色縁取りする。ハイライトのピボット冪ブーストと玉ボケ強調も備える。

![CoolBlur](docs/images/effects/36_coolblur.jpg)

ソース: [`tracks/36_coolblur`](tracks/36_coolblur/)

### Sa_stepprint

ステッププリンティング（コマ保持＋シャッター合成）。保持したコマの窓内のフレームを平均やブレンドモードで合成する時間方向のエフェクト。

![Sa_stepprint](docs/images/effects/37_stepprint.jpg)

ソース: [`tracks/37_stepprint`](tracks/37_stepprint/)

### Sikiiti

二値化しきい値。Alpha・Luminance・各チャンネル・彩度・色相・指定色からの距離など15種の量をしきい値で二値化する。

![Sikiiti](docs/images/effects/38_sikiiti.jpg)

ソース: [`tracks/38_sikiiti`](tracks/38_sikiiti/)

### Sa_dither

Bayer順序ディザ。2x2〜16x16のBayerマトリクスで階調を落とし、RGB各チャンネルまたは輝度に適用できる。

![Sa_dither](docs/images/effects/40_dither.jpg)

ソース: [`tracks/40_dither`](tracks/40_dither/)

### Sa_halftone

印刷式ハーフトーンスクリーン。Dot・Line・Cross・Squareの網点形状を、輝度またはRGB各チャンネルに対してスクリーン角付きで適用する。

![Sa_halftone](docs/images/effects/41_halftone.jpg)

ソース: [`tracks/41_halftone`](tracks/41_halftone/)

### Sa_stitch

クロスステッチ刺繍化。画像をステッチのグリッドに分解し、各セルを2本の斜め糸の「X」で描く。糸の色はセル中心のサンプルで、糸が覆わない場所は後ろの布が透ける。

![Sa_stitch](docs/images/effects/43_stitch.jpg)

ソース: [`tracks/43_stitch`](tracks/43_stitch/)

### Sa_weave

バスケット織り。画像を横帯と縦帯に切り、市松状に上下を交互させ、各帯を円筒のように陰影して帯方向にだけずらす。

![Sa_weave](docs/images/effects/44_weave.jpg)

ソース: [`tracks/44_weave`](tracks/44_weave/)

### Sa_hexpixel

多角形モザイク。辺数でタイル形状が変わり、3=三角形・4=正方形・6=六角形は厳密タイリング、それ以外は六角格子上にN角形をスタンプする。各タイルはセルのサンプル点の色で一色に塗る。

![Sa_hexpixel](docs/images/effects/45_hexpixel.jpg)

ソース: [`tracks/45_hexpixel`](tracks/45_hexpixel/)

### Sa_toon 2

輝度を段階化してセル調に整え、Sobelのインク線を重ねるエフェクト。Levelsで階調数、Saturationで彩度、Edge Thresholdで線の出やすさを調整できる。

![Sa_toon 2](docs/images/effects/48_toon.jpg)

ソース: [`tracks/48_toon`](tracks/48_toon/)

### Sa_xdog

XDoG（拡張Difference of Gaussians）による線画抽出エフェクト。インク色と紙色を指定でき、Paper Opacityで元の絵への重ね方も調整できる。

![Sa_xdog](docs/images/effects/49_xdog.jpg)

ソース: [`tracks/49_xdog`](tracks/49_xdog/)

### Sa_repeat

レイヤーをCopies回複製し、コピーごとにオフセット・回転・スケールをアンカー中心に累積適用、不透明度をStart→Endでランプさせるリピーター。

![Sa_repeat](docs/images/effects/65_repeat.jpg)

ソース: [`tracks/65_repeat`](tracks/65_repeat/)

### Sa_subdiv

再帰四分木分割による階層モザイク。詳細の分散が大きいセルだけを再帰的に4分割するので、顔や文字は細かく、空のような平坦部は大きな一枚のまま残る。

![Sa_subdiv](docs/images/effects/66_subdiv.jpg)

ソース: [`tracks/66_subdiv`](tracks/66_subdiv/)

### Sa_attractor

ストレンジ・アトラクター（De Jong / Clifford / Svensson / Fractal Dream）を有界な流れ場として読み、絵をその折り目と盆地に沿って引きずるエフェクト。

![Sa_attractor](docs/images/effects/67_attractor.jpg)

ソース: [`tracks/67_attractor`](tracks/67_attractor/)

### Sa_trimesh

画面をドロネー三角形メッシュで近似するローポリ化。平坦なところは大きな三角形、顔や輪郭などの細部は小さな三角形が密に集まる。

![Sa_trimesh](docs/images/effects/75_trimesh.jpg)

ソース: [`tracks/75_trimesh`](tracks/75_trimesh/)

### Sa_fieldline

画像のエッジから作った方向場に沿って絵を梳くフローフィールド移流。シルエットの引き伸ばし（Stretch）、フローグロー、LIC線画も同じ場で駆動する。

![Sa_fieldline](docs/images/effects/76_fieldline.jpg)

ソース: [`tracks/76_fieldline`](tracks/76_fieldline/)

### CohDiffusion

コヒーレンス強調拡散（Weickert 1999）。輝度から作った構造テンソルが異方性拡散を操り、流れのある構造に沿って滲んで、横切る方向にはほぼ止まる。

![CohDiffusion](docs/images/effects/82_coherence_diffusion.jpg)

ソース: [`tracks/82_coherence_diffusion`](tracks/82_coherence_diffusion/)

### Sa_paint

画家風ストローク画法の統合エフェクト。Hertzmann 1998のPainterlyを核に、Impressionism / Pointillism / Van Goghなど8モードをMode切替で1つにまとめたもの。

![Sa_paint](docs/images/effects/84_paint.jpg)

ソース: [`tracks/84_paint`](tracks/84_paint/)

### Sa_csinvert

色空間反転エフェクト。RGB / HSV / HSL / YIQ / CIELAB / Oklabの6色空間のいずれかへ変換し、選んだチャンネルだけを反転して戻す。

![Sa_csinvert](docs/images/effects/85_csinvert.jpg)

ソース: [`tracks/85_csinvert`](tracks/85_csinvert/)

### Fastsharp

超高速アンシャープマスク。3ボックスブラーのスライディングウィンドウ実装のため、Radiusを上げても処理コストは増えない。

![Fastsharp](docs/images/effects/86_fastsharp.jpg)

ソース: [`tracks/86_fastsharp`](tracks/86_fastsharp/)

### Anaflare

アナモルフィック・レンズフレア。明部から横方向のストリークとゴーストを生成し、Squeezeでアナモルフィック圧縮の度合いを調整できる。

![Anaflare](docs/images/effects/87_anaflare.jpg)

ソース: [`tracks/87_anaflare`](tracks/87_anaflare/)

### SaHatchingYmm4

画像のトーンに応じて、構造に沿った細線を6段階の密度で重ねる2Dハッチング。Inkは白紙に黒の線を描き、Colour PrintはRGBの3版を乗算する（版ずれMisregistration付き）。

![SaHatchingYmm4](docs/images/effects/88_hatching.jpg)

ソース: [`tracks/88_hatching`](tracks/88_hatching/)

### Sa_grain

AEの「グレイン（追加）」と同じ考え方で映像にフィルムの粒を足す、YMM4専用エフェクト。20種のプリセットを土台に、強さ・サイズ・色・合成モード・シャドウ/中間調/ハイライトへのかかり方などを調整できる。

![Sa_grain](docs/images/effects/90_grain.jpg)

ソース: [`tracks/90_grain`](tracks/90_grain/)
## ビルド方法

必要なもの: Rust（stable）、.NET SDK 10、YMM4 本体
（参照用 DLL の取得元として）。

1. ネイティブ DLL をビルドします（Windows 上、または
   cargo-xwin でのクロスビルド）。

   ```
   cargo build --release -p color_kuwahara_ffi
   ```

   全プラグイン分は各 `tracks/<トラック>/crates/*_ffi` クレートを
   同様にビルドしてください。成果物は
   `target/x86_64-pc-windows-msvc/release/` に出ます。

2. C# プラグインをビルドします。`YMM4DirPath` に YMM4 の
   インストール先（末尾の `\` を含む）を指定します。

   ```
   dotnet build tracks/04_color_kuwahara/ymm4/ColorKuwaharaYmm4.csproj -c Release -p:YMM4DirPath="C:\path\to\YukkuriMovieMaker_v4_Lite\"
   ```

   ビルド後、`user/plugin/<プラグイン名>/` へ自動コピーされます
   （`-p:SkipYmm4Copy=true` で無効化できます）。

## 構成

- `tracks/<トラック>/ymm4/` — C# プラグイン本体
- `tracks/<トラック>/crates/*_ffi/` — Rust 側 C ABI ラッパー
- `tracks/<トラック>/crates/*_plugin/src/` — エフェクトコア
  （FFI クレートが `effect.rs` を取り込みます）
- `crates/` — 共有クレート（色空間、決定的数学、Kuwahara、
  GPU エンジンなど）

## ライセンス

MIT License（[LICENSE](LICENSE)）。
YMM4 本体の DLL は参照のみで、本リポジトリには含まれていません。
