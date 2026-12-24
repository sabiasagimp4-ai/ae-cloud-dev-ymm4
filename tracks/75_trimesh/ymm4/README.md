# Sa_trimesh for YMM4（ネイティブ方式）

Track 75 Sa_trimesh（画面をドロネー三角形メッシュで近似する：平坦な
ところは大きな三角形、顔や輪郭などの細部は小さな三角形が密に集まる
ローポリ化）を YMM4（ゆっくりMovieMaker4）の映像エフェクトとして
動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、
`trimesh_ffi.dll`（`crates/trimesh_ffi` の C ABI）をプロセス内で
直接呼ぶ。.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も
.aex もワーカープロセスも使わない。構成は Track 16 Spectral /
Track 49 XDoG / Track 66 Subdiv の YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `TrimeshEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Triangle Count / Detail / Edge Importance / Luminance Importance / Color Importance / Uniform / Random / Color Space / Output / Wire Color / Random Seed / Amount） |
| `TrimeshProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `TrimeshYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/trimesh_ffi/` | Rust 側。ABI の正典はそちらの README |

ポップアップ 2 つ（Color Space / Output）と色（Wire Color）は YMM4 の
慣例に従いキーフレーム対象外のプロパティで、色は R, G, B を 0〜1 に
正規化してネイティブへ渡す。スカラー 9 個は `Animation` でキーフレーム
対応。整数パラメーター（Triangle Count / Random Seed）は `Animation` の
値をそのままネイティブへ渡し、ネイティブ側で整数化する。

## AE 版との仕様差

- **メッシュの位相**: メッシュは画面全体の構造で、AE 版はレイヤー全体を
  チェックアウトしてレイヤー座標で組む。YMM4 版もフレーム全体から組むが、
  候補点の格子はアイテムのフレーム左上が原点になるため、AE でレイヤーを
  トリミングした状態とは位相が一致しない場合がある（フルフレームでは一致）。
- **解析スケール**: メッシュの粗さはレイヤー寸法と Triangle Count から
  決まる解析スケールに依存する。AE 版は PreRender でレイヤー寸法から
  計算し、こちらはフレーム寸法から同じ式で計算する。パラメーター自体に
  ダウンスケール係数（`ds`）で拡縮されるものは無いので、解像度が変われば
  寸法経由で効きが変わるのは AE 版と同じ。
- **出力 α**: エフェクト自身が計算する（入力 α の三角形平均）。
  Wireframe 出力では線でない画素が透明になる（AE 版と同じ性質）。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p trimesh_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/75_trimesh/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/75_trimesh/ymm4 -c Release
```

ビルド後、`TrimeshYmm4.dll` と `trimesh_ffi.dll` が
`$(YMM4DirPath)user\plugin\TrimeshYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\TrimeshYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_trimesh」が出る。スカラーパラメーターはキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\TrimeshYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Wire Color の `[ColorPicker]` の既定値（黒）の効き、ポップアップ
  2 つの表示名、整数スライダー（Triangle Count / Random Seed）の丸めの効きは
  実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
