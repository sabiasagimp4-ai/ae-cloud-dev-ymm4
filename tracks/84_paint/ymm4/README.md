# Sa_paint for YMM4（ネイティブ方式）

Track 84 Sa_paint（画家風ストローク画法の統合：Hertzmann 1998 の
Painterly を核に、Fast Paint Texture（2002）/ Moments（Shiraishi &
Yamaguchi 2000）/ Artistic Vision（Gooch ら 2002）/ Hays & Essa 2004 の
プリセット 3 種（Impressionism / Pointillism / Van Gogh）/ Composition
（Lindemeier ら 2016）の 8 モードを Mode 切替で 1 つにまとめたもの）を
YMM4（ゆっくりMovieMaker4）の映像エフェクトとして動かすプラグイン。
描画の実体は AE 版と同一の Rust 実装で、`paint_ffi.dll`
（`crates/paint_ffi` の C ABI）をプロセス内で直接呼ぶ。.aex を
ホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49
XDoG の YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `SaPaintEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Stroke Scale / Detail / Mix / Relief / Swirl / Seed / Mode） |
| `SaPaintProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `SaPaintYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/paint_ffi/` | Rust 側。ABI の正典はそちらの README |

Mode（ポップアップ）は YMM4 の慣例に従いキーフレーム対象外のプロパティで、
値は AE 版のポップアップ値（1 始まり）と一致させる。スカラー 6 個は
`Animation` でキーフレーム対応。整数パラメーター（Seed）は `Animation` の
値をそのままネイティブへ渡し、ネイティブ側で整数化する。

## AE 版との仕様差

- **ダウンスケール係数（ds）は無い**: AE 版にも ds は存在せず、コアは
  受け取ったバッファの寸法から画素スケールを導く。YMM4 でも渡した
  フレームの寸法そのままで描くため、同じ寸法なら AE と同じ絵になる
  （AE のプレビュー倍率で見た目が変わることもない）。
- **時刻パラメーターは無い**: ストローク配置は Seed から決まる決定論的な
  乱数列で、同じ画像・同じパラメーターでは常に同じ絵になる（スクラブ安全）。
  変化をアニメーションさせたい場合は Stroke Scale や Swirl 自体を
  キーフレームで動かす。
- **処理時間はモードで大きく違う**（AE 版 1080p 実測：Pointillism ≈1 秒、
  Moments / Artistic Vision ≈2.2 秒、Impressionism ≈3.3 秒、Painterly
  ≈5 秒、Composition ≈8.7 秒、Paint Texture ≈9 秒、**Van Gogh ≈50 秒**）。
  Van Gogh は σ=16·scale のテンソル平滑化が支配的で、アルゴリズム固有の
  コスト。YMM4 のプレビューでは重いモードは表示が止まって見えることがある。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p paint_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/84_paint/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/84_paint/ymm4 -c Release
```

ビルド後、`SaPaintYmm4.dll` と `paint_ffi.dll` が
`$(YMM4DirPath)user\plugin\SaPaintYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\SaPaintYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_paint」が出る。スカラーパラメーターはキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\SaPaintYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Mode ポップアップの表示名（8 種）、Seed スライダーの丸めの効き、
  Van Gogh モードの実時間（1080p で ≈50 秒級）の扱いは実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
