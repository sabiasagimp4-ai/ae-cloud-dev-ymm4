# Sa_halftone for YMM4（ネイティブ方式）

Track 41 Sa_halftone（印刷式ハーフトーンスクリーン）を YMM4（ゆっくりMovieMaker4）の
映像エフェクトとして動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、
`halftone_ffi.dll`（`crates/halftone_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG の
YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `HalftoneEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Shape / Cell Size / Screen Angle / Edge Softness / Channel / Ink Color / Paper Color / Amount） |
| `HalftoneProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `HalftoneYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/halftone_ffi/` | Rust 側。ABI の正典はそちらの README |

ポップアップ（Shape / Channel）と色（Ink Color / Paper Color）は YMM4 の慣例に従い
キーフレーム対象外のプロパティで、ポップアップは AE の 1 始まりの値、
色は R, G, B を 0〜1 に正規化してネイティブへ渡す。スカラー 4 つ
（Cell Size / Screen Angle / Edge Softness / Amount）は `Animation` でキーフレーム対応。

## AE 版との仕様差

- **スクリーンの原点**: ハーフトーンはレイヤー座標に固定される位置依存
  エフェクト。YMM4 ではアイテムのフレーム左上が原点になる（ABI は
  フルフレーム専用で原点を持たない）。アイテムをタイムライン上で動かしても
  模様はアイテムに付いて動く。AE でレイヤーをトリミングした状態とは
  模様の位相が一致しない場合がある。
- **ダウンスケール係数なし**: AE 版は Cell Size / Edge Softness が
  プレビュー解像度に応じて拡縮される（`ds`）が、YMM4 は常時フル解像度で
  処理するため無倍率で効く。AE のフル解像度レンダーとは一致する。
- **Screen Angle の有効範囲**: AE の角度パラメーターは実質無制限だが、
  YMM4 側は ±36000°（±100 回転）に制限した。スクリーンは周期的なので
  見た目への影響はない。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p halftone_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/41_halftone/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/41_halftone/ymm4 -c Release
```

ビルド後、`HalftoneYmm4.dll` と `halftone_ffi.dll` が
`$(YMM4DirPath)user\plugin\HalftoneYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\HalftoneYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_halftone」が出る。スカラーパラメーターはキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-26、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\HalftoneYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特にポップアップ（Shape / Channel の `[EnumComboBox]`）の表示名と
  既定値の効きは実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
