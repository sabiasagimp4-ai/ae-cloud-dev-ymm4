# Sa_saido for YMM4（ネイティブ方式）

Track 09 Sa_saido（彩度だけを変えるエフェクト。どの色空間で彩度を変えるかを
25 種類から選べる）を YMM4（ゆっくりMovieMaker4）の映像エフェクトとして
動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、
`sa_saido_ffi.dll`（`crates/sa_saido_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG /
Track 48 Toon の YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `SaidoEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（色空間 / 彩度 / 入力のガンマ） |
| `SaidoProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `SaidoYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/sa_saido_ffi/` | Rust 側。ABI の正典はそちらの README |

ポップアップ 2 つ（色空間 / 入力のガンマ）は YMM4 の慣例に従い
キーフレーム対象外のプロパティで、AE の 1 始まりの値をそのまま
ネイティブへ渡す。彩度だけが `Animation` でキーフレーム対応。
パラメーター名は AE 版に合わせて日本語のまま（aexlo で `#1`〜`#3` と
指定するのと同じ 3 つ）。

## AE 版との仕様差

- **実質なし**：saido は画素ごとの処理で近傍を読まず、パラメーターも
  ダウンスケール係数（`ds`）で拡縮されないため、YMM4 のフルフレーム出力は
  AE のフルフレームレンダーとビット単位で一致する。位置依存性
  （格子の位相など）も無い。
- 入力のガンマは色空間のうち線形光で動くもの（CIELAB・Oklab 等）でのみ
  効く。これは AE 版と同じ仕様。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p sa_saido_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/09_sa_saido/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/09_sa_saido/ymm4 -c Release
```

ビルド後、`SaidoYmm4.dll` と `sa_saido_ffi.dll` が
`$(YMM4DirPath)user\plugin\SaidoYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\SaidoYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_saido」が出る。彩度はキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\SaidoYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特にポップアップ 2 つ（色空間 25 種 / 入力のガンマ）の表示名と
  既定値（CIELAB / sRGB）の効きは実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
