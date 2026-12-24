# L0 Gradient Minimization for YMM4（ネイティブ方式）

Track 13 L0 Gradient Minimization（L0 勾配最小化で R・G・B を別々の λ で
平らにするフィルター）を YMM4（ゆっくりMovieMaker4）の映像エフェクトとして
動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、`l0_gradient_ffi.dll`
（`crates/l0_gradient_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG の
YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `L0GradientEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Lambda R / Lambda G / Lambda B / Lambda Scale） |
| `L0GradientProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `L0GradientYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/l0_gradient_ffi/` | Rust 側。ABI の正典はそちらの README |

色・ポップアップ・チェックボックス・ポイントのパラメーターは無く、
全 4 パラメーターがスカラー（`Animation`）でキーフレーム対応。
ネイティブへは AE 版のパラメーター順にそのまま渡す（全 4 スロット、
Lambda Scale は AE と同じ % 単位）。

## AE 版との仕様差

- **母集団はアイテムのフレーム全体**: L0 平滑化は画像全体の最適化
  （周期境界の FFT ソルバー）で、全画素の結果がフレーム全体に依存する。
  AE 版はレイヤー全体をもらって全体を解いてから切り出すのに対し、
  YMM4 版はアイテムのフレームがそのまま母集団になる。アイテムが
  フレーム全体でない場合、AE でレイヤー全体にかけるのとは結果が
  異なり、周期境界もフレームの端どうしで効く。部分描画は無いので、
  同じ画素に対する出力は AE のフルフレームレンダーとビット単位で一致する。
- **ダウンスケール係数なし**: λ は AE 側でも `ds` で拡縮されない
  （画素勾配へのしきい値のため）。YMM4 は常時フル解像度で処理するので
  一致するのは AE のフル解像度レンダーで、AE の 1/2・1/4 画質プレビュー
  （縮小で勾配が大きくなり効きが変わる）とは見た目が少し違う。
- **重さ**: 既定の λ では 1920×1080 で 1 枚数秒かかる（ソルバーの反復が
  3 チャンネルで計 69 回）。AE 版と同じ重さで、YMM4 でもプレビューは
  重くなる。恒等（λ 全部 0、または Lambda Scale 0）のときだけ即座に返る。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p l0_gradient_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/13_l0_gradient/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/13_l0_gradient/ymm4 -c Release
```

ビルド後、`L0GradientYmm4.dll` と `l0_gradient_ffi.dll` が
`$(YMM4DirPath)user\plugin\L0GradientYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\L0GradientYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「L0 Gradient Minimization」が出る。全パラメーターがキーフレーム対応。
- 計算は GPU（wgpu / Vulkan）で行う。480×270 以下のフレーム、GPU が使えない環境、
  GPU がエラーを返したときは自動で CPU 計算になる（環境変数 `ONMK_NO_GPU` で常に CPU）。
  最初の 1 フレームだけは GPU の準備で 0.1〜0.4 秒ほどかかる。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\L0GradientYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Lambda スライダーの F4 表示（0.002 等の小さい値の効き）と、
  アイテムがフレーム全体でない場合の平滑化の効き方は実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
