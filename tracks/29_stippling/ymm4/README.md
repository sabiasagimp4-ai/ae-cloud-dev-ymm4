# Stippling for YMM4（ネイティブ方式）

Track 29 Stippling（重み付きボロノイ点描：暗さに比例した密度で点を撒き、
Lloyd 緩和で整え、点の半径を局所的な暗さで育てる。輪郭にはエッジ点を沿わせ、
白紙に黒インクで描く）を YMM4（ゆっくりMovieMaker4）の映像エフェクトとして
動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、`stippling_ffi.dll`
（`crates/stippling_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG の
YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `StipplingEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Points / Edge Points / Dot Size / Contrast / Mix） |
| `StipplingProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `StipplingYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/stippling_ffi/` | Rust 側。ABI の正典はそちらの README |

全パラメーターがスカラー（`Animation`）でキーフレーム対応。
ネイティブへは AE 版のパラメーター順に渡す（全 5 スロット）。

## AE 版との仕様差

- **母集団はアイテムのフレーム**: ドットの配置は全体依存（暗さ場・Lloyd
  緩和・エッジ場はすべてフレーム全体に渡る）で、AE 版はレイヤー全体を
  母集団にする。YMM4 版はアイテムのフレーム全体を渡すため、アイテムが
  フレーム全体でない場合は AE のレイヤー基準の結果と配置が変わる。
  アイテムがフレーム全体なら AE のフルフレームレンダーとビット単位で一致する。
- **ダウンスケール係数なし（差は無い）**: AE 版でも内部バッファは長辺 640
  固定で、ドット半径はフレーム長辺に対する比で決まるため、ホストの縮小率で
  拡縮されるパラメーターが存在しない。
- **透明画素の隠れた色**: コアは暗さ場とエッジ場を α を無視して straight 色
  から作るが、premultiplied 入力からは α=0 の画素の色は復元できない。
  完全透明な画素の近くではドットの配置が AE 版と変わり得る（α>0 は正確）。
  なお出力 α 自体は入力の素通しで、ドットは RGB の合成として描かれる
  （紙とインクは色の話であって α は変わらない）。
- **部分描画なし**: AE 版は SmartRender の部分チェックアウト（全体を
  描いて切り出す）を持つ。YMM4 はフレーム全体を渡すため、この ABI は
  フルフレーム専用で、出力は `effect::render` とビット単位で一致する
  （premultiplied 空間での比較。stippling_ffi の README 参照）。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p stippling_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/29_stippling/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/29_stippling/ymm4 -c Release
```

ビルド後、`StipplingYmm4.dll` と `stippling_ffi.dll` が
`$(YMM4DirPath)user\plugin\StipplingYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\StipplingYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Stippling」が出る。全パラメーターがキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
  計算量は内部バッファ（長辺 640）と点数で決まり、既定値（Points 13000、
  Lloyd 緩和 12 回）でも 1 フレームに秒オーダーかかり得る（AE 版も同じ）。
  点の位置は固定シードで決まるため、アニメーションでは点群は各フレーム
  独立に配置される（時間方向の連続性はない。AE 版も同じ）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\StipplingYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Contrast の既定値表示と、アイテムがフレーム全体でない場合の
  ドット配置は実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
