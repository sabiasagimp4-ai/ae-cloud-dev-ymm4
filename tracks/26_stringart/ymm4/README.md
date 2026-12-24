# StringArt for YMM4（ネイティブ方式）

Track 26 StringArt（貪欲な計算機ストリングアート：ピン間に糸を張り続け、
糸の密度で画像を描く）を YMM4（ゆっくりMovieMaker4）の映像エフェクトとして
動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、`stringart_ffi.dll`
（`crates/stringart_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG の
YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `StringArtEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Lines / Pins / Opacity / Mix / Center X / Center Y / Radius / Mode） |
| `StringArtProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `StringArtYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/stringart_ffi/` | Rust 側。ABI の正典はそちらの README |

Mode（ポップアップ）は YMM4 の慣例に従いキーフレーム対象外の
列挙プロパティ（`[EnumComboBox]`、値は AE 版の 1 始まりと一致）で、
スカラー 7 つは `Animation` でキーフレーム対応。
ネイティブへは AE 版のパラメーター順に渡す（全 8 スロット）。

## AE 版との仕様差

- **母集団はアイテムのフレーム**: 糸の配置は全体依存で、AE 版はレイヤー
  全体を母集団にする。YMM4 版はアイテムのフレーム全体を渡すため、
  アイテムがフレーム全体でない場合は AE のレイヤー基準の結果と配置が
  変わる。アイテムがフレーム全体なら AE のフルフレームレンダーと
  ビット単位で一致する。
- **ダウンスケール係数なし（差は無い）**: AE 版でも内部解像度
  （Circle は 512×512、Full Frame は長辺 640）と半径・中心の % 指定は
  ホストの縮小率で拡縮されないため、ABI に ds が無いことで失うものはない。
- **透明画素の隠れた色**: コアは目標の暗さを α を無視して straight 色から
  作るが、premultiplied 入力からは α=0 の画素の色は復元できない。
  完全透明な画素の近くでは糸の配置が AE 版と変わり得る（α>0 は正確）。
- **部分描画なし**: AE 版は SmartRender の部分チェックアウト（全体を
  描いて切り出す）を持つ。YMM4 はフレーム全体を渡すため、この ABI は
  フルフレーム専用で、出力は `effect::render` とビット単位で一致する
  （premultiplied 空間での比較。stringart_ffi の README 参照）。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p stringart_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/26_stringart/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/26_stringart/ymm4 -c Release
```

ビルド後、`StringArtYmm4.dll` と `stringart_ffi.dll` が
`$(YMM4DirPath)user\plugin\StringArtYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\StringArtYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「StringArt」が出る。スカラーパラメーターがキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
  貪欲な糸引きは逐次処理で、既定値でも 1 フレームに秒オーダーの時間がかかる
  （内部解像度は固定なので入力サイズにはほぼ依存しない。AE 版も同じ）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\StringArtYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Mode ポップアップの表示名と、アイテムがフレーム全体でない
  場合の糸の配置は実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
