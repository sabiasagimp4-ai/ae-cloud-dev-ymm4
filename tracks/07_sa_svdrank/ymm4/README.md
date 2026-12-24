# Sa_svdrank for YMM4（ネイティブ方式）

Track 07 Sa_svdrank（画像を行列とみなして特異値分解し、上位の特異値だけで
描き戻す低ランク近似）を YMM4（ゆっくりMovieMaker4）の映像エフェクトとして
動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、
`sa_svdrank_ffi.dll`（`crates/sa_svdrank_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG の
YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `SvdrankEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Rank Mode / Rank / Energy / Channels / Center / View / Mix / Alpha） |
| `SvdrankProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `SvdrankYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/sa_svdrank_ffi/` | Rust 側。ABI の正典はそちらの README |

ポップアップ 4 つ（Rank Mode / Channels / View / Alpha）とチェックボックス
（Center）は YMM4 の慣例に従いキーフレーム対象外のプロパティで、
ポップアップは AE 版の 1 始まりの値をそのままネイティブへ渡す。
スカラー 3 つ（Rank / Energy / Mix）は `Animation` でキーフレーム対応。
このエフェクトには色パラメーターが無いので、f64 スロットは AE パラメーターと
同じ 8 個。

## AE 版との仕様差

- **分解の対象範囲**: SVD は画像全体に依存するため、AE 版は常にレイヤー全体を
  チェックアウトして部分描画を切り出す。YMM4 版ではプロセッサが受け取る
  アイテムのフレーム全体がそのまま分解対象になる。AE でレイヤーの一部だけを
  切り取って使う場合とは分解結果が異なる（全体を使う点は同じ）。
- **ダウンスケール係数（ds）**: このエフェクトには AE 境界でも `ds` は無い
  （Rank は解像度に依らない個数で、間引き表示でもそのまま使う設計）。
  したがって YMM4 版が常時フル解像度で処理することによる見た目の差は無い。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p sa_svdrank_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/07_sa_svdrank/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/07_sa_svdrank/ymm4 -c Release
```

ビルド後、`SvdrankYmm4.dll` と `sa_svdrank_ffi.dll` が
`$(YMM4DirPath)user\plugin\SvdrankYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\SvdrankYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_svdrank」が出る。スカラーパラメーターはキーフレーム対応。
- 計算は GPU（wgpu / Vulkan）で行う。480×270 以下のフレーム、GPU が使えない環境、
  GPU がエラーを返したときは自動で CPU 計算になる（環境変数 `ONMK_NO_GPU` で常に CPU）。
  最初の 1 フレームだけは GPU の準備で 0.1〜0.4 秒ほどかかる。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
  1080p の既定設定で 1 フレーム約 0.6〜0.7 秒（ネイティブ実測、AE 版 README 参照）。
  プレビュー再生では重いので注意。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\SvdrankYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特にポップアップ 4 つの表示名、Center のトグルの効き、Rank の整数スライダーの
  丸めの効きは実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
