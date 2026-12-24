YMM4用エフェクト集 v{version}（44本）

■ 入れ方
1. YMM4を閉じる。
2. 使いたい .ymme をダブルクリックして、画面の案内に従う。
3. YMM4を開くと、映像エフェクトの「加工」に出る。

前の版が入っている場合も同じ手順で上書きされる。
消すときは、YMM4のフォルダの user\plugin から、その名前のフォルダを削除する。

■ 動く環境
・64ビット版の Windows
・YMM4 v{ymm4} 用に作成。.NET 10 で動く古い YMM4（v4.57 など）では読み込めない
・GPU（Vulkan対応）があると、対応しているエフェクトは速くなる。無くてもCPUで動く
・発行元の署名は付けていないので、Windowsの警告が出ることがある

■ 一覧
名前は YMM4 での表示名。ms は1080pで1コマにかかる時間の目安（開発に使ったPC、初期設定、30ms以下なら30fpsでほぼ間に合う）。

【絵画・線画】
・Color Kuwahara（ColorKuwaharaYmm4.ymme）約12ms
    色ごとに筆の大きさを変えられる、油絵風のなめらかなフィルター
・Channel Kuwahara（ChannelKuwaharaYmm4.ymme）約9ms
    チャンネルごとに別のサイズでかける油絵風。版ずれみたいな色のふちが出る
・Sa_paint（SaPaintYmm4.ymme）約36ms
    筆のストロークで描き直す。画法をモードで切り替え
・Abstraction（AbstractionYmm4.ymme）約16ms
    色を平らにして暗い線を足す、イラスト調
・L0 Gradient Minimization（L0GradientYmm4.ymme）約28ms
    輪郭を残して、細かい模様だけ平らにする
・Sa_toon 2（ToonYmm4.ymme）約10ms
    明るさを段階にして線を重ねるセル画風
・Sa_xdog（XdogYmm4.ymme）約7ms
    線画の抽出
・Line Integral Convolution（LicYmm4.ymme）約15ms
    輪郭の流れに沿った筋を入れる

【レンズ・光】
・Anamorphic（AnamorphicYmm4.ymme）約10ms
    アナモルフィックレンズの横すじと縦長のにじみ
・Anaflare（AnaflareYmm4.ymme）約42ms
    画面の明るい所から出るアナモルフィックフレア
・Astigmatism（AstigmatismYmm4.ymme）約8ms
    非点収差のボケ
・Petzval（PetzvalYmm4.ymme）約16ms
    周辺がぐるぐる回るボケ
・Spectral（SpectralYmm4.ymme）約7ms
    外側ほど広がる色収差
・Sa_crosschroma（CrossChromaYmm4.ymme）約9ms
    絵の勾配に沿って色をずらす色収差
・PowerBlur（PowerBlurYmm4.ymme）約13ms
    明るい所が強く残るブラー

【色】
・Sa_saido（SaidoYmm4.ymme）約10ms
    彩度だけを変える。色空間を選べる。初期設定では絵は変わらない
・Sa_csinvert（SaCsinvertYmm4.ymme）約11ms
    選んだ色空間での反転。チャンネルごとに強さを変えられる
・AoHue（AoHueYmm4.ymme）約13ms
    線が密な所の色を濃くする
・Sikiiti（SikiitiYmm4.ymme）約12ms
    二値化。初期設定では、明るさが50%以上の所が白、それ以外が透明になる。基準は15種から選べる

【網点・モザイク】
・Sa_dither（DitherYmm4.ymme）約11ms
    規則的な点模様のディザ
・Sa_halftone（HalftoneYmm4.ymme）約15ms
    印刷の網点
・Sa_hexpixel（HexpixelYmm4.ymme）約15ms
    多角形のモザイク
・Sa_trimesh（TrimeshYmm4.ymme）約36ms
    三角形のローポリ風
・Sa_stitch（StitchYmm4.ymme）約15ms
    クロスステッチの刺繍風
・Sa_weave（WeaveYmm4.ymme）約14ms
    かごのような織り模様

【変形・そのほか】
・CentroidBlur（CentroidBlurYmm4.ymme）約6ms
    明るい所がふくらむようなワープ
・Sa_displacedge（DisplaceEdgeYmm4.ymme）約10ms
    輪郭を液体ガラスのように曲げる
・Sa_svdrank（SvdrankYmm4.ymme）約39ms
    絵を縦横の縞の重ね合わせに分けて、少ない枚数で描き戻す
・Sa_repeat（RepeatYmm4.ymme）約24ms
    複製を少しずつずらして並べる。初期設定では絵は変わらない
・Sa_stepprint（StepPrintYmm4.ymme）約15ms
    コマを止めて重ねる残像。動く映像で効く
・Sa_fastsharp（FastsharpYmm4.ymme）約13ms
    シャープ
・Sa_grain（SaGrainYmm4.ymme）約11ms
    フィルムの粒。プリセット20種

【少し重め】　プレビューはコマ落ちする。書き出し向け
・Sa_subdiv（SubdivYmm4.ymme）約61ms
    細かい所だけ小さく割れるモザイク
・Sa_hatching（SaHatchingYmm4.ymme）約77ms
    細い線を重ねる版画風
・Sa_voronize（VoronizeYmm4.ymme）約78ms
    ボロノイのセル模様
・Vector Warp（VectorWarpYmm4.ymme）約102ms
    絵をベクターパスにして変形する
・CohDiffusion（CohDiffusionYmm4.ymme）約120ms
    流れに沿ってにじませる
・Sa_attractor（AttractorYmm4.ymme）約151ms
    ストレンジアトラクターの流れで絵をゆがめる
・CoolBlur（CoolBlurYmm4.ymme）約163ms
    色が分かれるレンズブラー
・Sa_inshou（InshouYmm4.ymme）約171ms
    印象派の筆触分割
・SketchLines（SketchLinesYmm4.ymme）約230ms
    手描きの線で描き直す
・Stippling（StipplingYmm4.ymme）約251ms
    点描
・StringArt（StringArtYmm4.ymme）約253ms
    糸かけアート
・Sa_fieldline（FieldlineYmm4.ymme）約355ms
    輪郭から作った流れに沿って絵を引きずる

■ 注意
・最初の1コマは準備のため、上の目安より長くかかる。
・サイズや回数を上げると重くなる。

■ ライセンス
MIT License。無償・有償を問わず、作った動画にも自由に使える。無保証。再配布するときは LICENSE.txt と THIRD_PARTY_LICENSES.txt を一緒に付けること（各 .ymme の中にも入っている）。
onmokoworks さんの onmk-aeplugin-rust-template（MIT）をもとにしている。YMM4・After Effects の公式のものではない。
