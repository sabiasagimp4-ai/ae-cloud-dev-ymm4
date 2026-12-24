# CohDiffusion for YMM4（ネイティブ方式）

Track 82 CohDiffusion（コヒーレンス強調拡散：輝度から作った構造テンソルが
異方性拡散を操り、流れのある構造に沿って滲んで横切る方向にはほぼ止まる。
Weickert 1999）を YMM4（ゆっくりMovieMaker4）の映像エフェクトとして動かす
プラグイン。描画の実体は AE 版と同一の Rust 実装で、`cohdiffusion_ffi.dll`
（`crates/cohdiffusion_ffi` の C ABI）をプロセス内で直接呼ぶ。.aex を
ホスティングする方式（aex_ymm4）とは違い、aexlo も .aex もワーカープロセスも
使わない。構成は Track 16 Spectral / Track 49 XDoG の YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `CohDiffusionEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Iterations / Time Step / Coherence / Min Diffusion / Gradient Sigma / Integration Scale / Mix） |
| `CohDiffusionProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `CohDiffusionYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/cohdiffusion_ffi/` | Rust 側。ABI の正典はそちらの README |

色・ポップアップは無いので、スカラー 7 個すべてが `Animation` でキーフレーム
対応。整数パラメーター（Iterations）は `Animation` の値をそのままネイティブへ
渡し、ネイティブ側で整数化する。

## AE 版との仕様差

- **ダウンスケール係数（ds）**: AE 版では Gradient Sigma / Integration Scale が
  `ds` で拡縮されるが、ABI に `ds` は無く、YMM4 では常時フル解像度
  （AE の ds=1 相当）で処理する。
- **既定値の f32 の広がり**: AE では未操作のフロートスライダーの既定値が f32 で
  広がって届く（Time Step 0.15000000596046448 等。FFI の NULL 既定はこちらに
  合わせてある）。YMM4 版の `Animation` 既定値はきれいな小数（0.15 等）で、
  ネイティブには正確な f64 として渡る。結果の差は 8 bit の 1 段をはるかに下回る。
- **時刻パラメーターは無い**: 拡散はフレーム状態を持たず、同じ画像・同じ
  パラメーターでは常に同じ結果になる（スクラブ安全）。流れの伸びを
  アニメーションさせたい場合は Iterations 自体をキーフレームで動かす。
- **位相差は無い**: 拡散は全画面・位置非依存の演算なので、アイテムの切り抜きで
  結果がずれることはない。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p cohdiffusion_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/82_coherence_diffusion/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/82_coherence_diffusion/ymm4 -c Release
```

ビルド後、`CohDiffusionYmm4.dll` と `cohdiffusion_ffi.dll` が
`$(YMM4DirPath)user\plugin\CohDiffusionYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\CohDiffusionYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「CohDiffusion」が出る。全パラメーターがキーフレーム対応。
- 計算は GPU（wgpu / Vulkan）で行う。480×270 以下のフレーム、GPU が使えない環境、
  GPU がエラーを返したときは自動で CPU 計算になる（環境変数 `ONMK_NO_GPU` で常に CPU）。
  最初の 1 フレームだけは GPU の準備で 0.1〜0.4 秒ほどかかる。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
  処理時間は画素数 × Iterations に比例する：AE 版の実測では 1080p・既定
  （250 回）で数秒オーダー（この開発 VM では user CPU 約 13.6 秒、単独
  実行の wall 約 9.6 s 相当）。Iterations を上げるほど重くなる点に注意。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\CohDiffusionYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に小さい既定値のスライダー（Coherence / Min Diffusion の F4 表示）の
  編集の効き、Iterations の丸めの効きは実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
