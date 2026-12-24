# Vector Warp for YMM4（ネイティブ方式）

Track 06 Vector Warp（画像をポスタリゼーションし、全領域をベクターパスへ
トレースして、Illustrator のパンク・膨張や Blender のデシメートに当たる変形と、
AE シェイプレイヤーのパス演算子群（結合・トリミング・オフセット・リピーター・
角丸・旋回・ウィグル・ジグザグ・乱流・極座標）をかけて描き戻す）を
YMM4（ゆっくりMovieMaker4）の映像エフェクトとして動かすプラグイン。
描画の実体は AE 版と同一の Rust 実装で、`vector_warp_ffi.dll`
（`crates/vector_warp_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG の
YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `VectorWarpEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（全 61 個） |
| `VectorWarpProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `VectorWarpYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/vector_warp_ffi/` | Rust 側。ABI の正典はそちらの README |

スカラー 50 個は `Animation` でキーフレーム対応。ポップアップ 10 個
（Path Type / View / Gap Fill / Merge Paths / Trim Multiple Paths /
Offset Line Join / Repeater Composite / Wiggle Points / Zig Zag Points /
Size Scaling）と色（Outline Color）は YMM4 の慣例に従いキーフレーム対象外。
ネイティブへは AE 版のパラメーター順に渡し、色は R, G, B の 3 スロットに
展開する（全 63 スロット）。

## AE 版との仕様差

- **ダウンスケール係数なし**: AE 版はピクセル系の設定（Smoothness、
  Min Region、Min Width、Denoise、Edge Smoothing、Edge Snap、オフセット量等）が
  ダウンスケール倍率（`ds`）で拡縮される。YMM4 は常時フル解像度で処理するため
  無倍率で効く。効きは AE のプレビュー（低解像度）とは違うが、AE の
  フル解像度レンダーとは一致する。
- **全体依存はそのまま**: 領域分割は画像全体に依存する。AE 版はレイヤー全体を
  チェックアウトしてから要求範囲を切り出すが、YMM4 版はアイテムのフレームが
  そのまま全体になる。アイテムがトリミングされている場合、領域の作られ方は
  AE でレイヤー全体を見た場合と異なりうる。
- **部分描画なし**: この ABI はフルフレーム専用で、出力は `effect::render` と
  ビット単位で一致する（premultiplied 空間での比較。vector_warp_ffi の README 参照）。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p vector_warp_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/06_vector_warp/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/06_vector_warp/ymm4 -c Release
```

ビルド後、`VectorWarpYmm4.dll` と `vector_warp_ffi.dll` が
`$(YMM4DirPath)user\plugin\VectorWarpYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\VectorWarpYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Vector Warp」が出る。スカラーパラメーターはキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
  1080p の既定設定で 1 フレームあたり 1 秒弱（開発 VM 実測）かかる重い処理。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\VectorWarpYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特にポップアップ 10 個の表示名、Outline Color の `[ColorPicker]` の
  既定値（黒）の効き、パラメーターが 61 個ある設定画面の表示は実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
