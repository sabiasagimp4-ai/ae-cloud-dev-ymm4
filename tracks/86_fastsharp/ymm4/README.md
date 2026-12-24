# Fastsharp for YMM4（ネイティブ方式）

Track 86 Sa_fastsharp（超高速アンシャープマスク）を YMM4
（ゆっくりMovieMaker4）の映像エフェクトとして動かすプラグイン。
描画の実体は AE 版と同一の Rust 実装で、`fastsharp_ffi.dll`
（`crates/fastsharp_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 38 Sikiiti / Track 16 Spectral の
YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `FastsharpEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Amount / Radius / Threshold / Luminance Only） |
| `FastsharpProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `FastsharpYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/fastsharp_ffi/` | Rust 側。ABI の正典はそちらの README |

パラメーターの扱い：

- Amount / Radius / Threshold は `Animation` でキーフレーム対応
  （AE 版と同じ範囲・既定値。Threshold は 0〜255 レベルの整数表示）。
- Luminance Only は YMM4 の慣例に従いキーフレーム対象外の
  チェックボックス（`[ToggleSlider]`）。ネイティブへは 0/1 で渡す。
- Fastsharp は近傍を読むエフェクトである。AE 版はレイヤー全体を
  レンダーしてマージン付きで切り出すが、YMM4 版はアイテムの
  フレーム全体を 1 枚の画像として渡すため、画像の端では
  ネイティブ側の clamp（端画素の複製）が効く。アイテムが
  フレーム全体を占める通常のケースでは AE 版と一致する。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p fastsharp_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/86_fastsharp/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/86_fastsharp/ymm4 -c Release
```

ビルド後、`FastsharpYmm4.dll` と `fastsharp_ffi.dll` が
`$(YMM4DirPath)user\plugin\FastsharpYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\FastsharpYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_fastsharp」が出る。
  Amount / Radius / Threshold はキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
  Radius を上げても処理コストは増えない（3 ボックスブラーの
  スライディングウィンドウ実装のため）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-29、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドした。この VM ではプロキシ経由の
  NuGet 復元が止まるため、参照パックはローカルソース
  （`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- YMM4 上での表示・動作確認は未実施（実機の YMM4 で確かめること）。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
