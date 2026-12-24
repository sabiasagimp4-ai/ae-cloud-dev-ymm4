# Sikiiti for YMM4（ネイティブ方式）

Track 38 Sikiiti（二値化しきい値）を YMM4（ゆっくりMovieMaker4）の
映像エフェクトとして動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、
`sikiiti_ffi.dll`（`crates/sikiiti_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG の
YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `SikiitiEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Mode / Threshold / Target Color / Invert） |
| `SikiitiProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `SikiitiYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/sikiiti_ffi/` | Rust 側。ABI の正典はそちらの README |

パラメーターの扱い：

- Mode（15種のポップアップ）と Target Color、Invert は YMM4 の慣例に従い
  キーフレーム対象外のプロパティ（`[EnumComboBox]` / `[ColorPicker]` /
  チェックボックス）。ネイティブへは Mode を AE の 1 始まりの値、
  Target Color を R, G, B の 0〜1、Invert を 0/1 で渡す。
- Threshold だけが `Animation` でキーフレーム対応（% 表示、AE 版と同じ
  0〜100・精度 1/100）。
- Sikiiti は画素独立で、AE 版のダウンスケール係数（`ds`）で効きが変わる
  パラメーターを持たないため、YMM4（常時フル解像度）との見た目の差は無い。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p sikiiti_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/38_sikiiti/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/38_sikiiti/ymm4 -c Release
```

ビルド後、`SikiitiYmm4.dll` と `sikiiti_ffi.dll` が
`$(YMM4DirPath)user\plugin\SikiitiYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\SikiitiYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sikiiti」が出る。Threshold はキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-26、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\SikiitiYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- YMM4 上での表示・動作確認は未実施（実機の YMM4 で確かめること）。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
