# SketchLines for YMM4（ネイティブ方式）

Track 30 SketchLines（DrawingBotV3 Sketch Lines PFM：画像の暗さを貪欲に
被覆する手描き風スケッチ線、白地に黒インク）を YMM4（ゆっくりMovieMaker4）の
映像エフェクトとして動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、
`sketchlines_ffi.dll`（`crates/sketchlines_ffi` の C ABI）をプロセス内で
直接呼ぶ。.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG /
Track 62 Contour の YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `SketchLinesEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Density / Max Length / Pen Width / Directionality / Mix） |
| `SketchLinesProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `SketchLinesYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/sketchlines_ffi/` | Rust 側。ABI の正典はそちらの README |

全パラメーターがスカラー（`Animation`）でキーフレーム対応。
ネイティブへは AE 版のパラメーター順にそのまま渡す（全 5 スロット。
色・ポップアップ・ポイントが無いため展開は無い）。

## AE 版との仕様差

- **レイアウトの母集団**: 線のレイアウトはフレーム全体の暗さフィールド
  （フレームを各軸 1/2 に間引いたもの）で決まる。AE 版はレイヤー全体を
  母集団として部分描画を切り出すが、この ABI はフルフレーム専用のため、
  YMM4 ではアイテムのフレーム全体が母集団になる。アイテムがレイヤーの
  一部だけを切り出した状態では、AE のレイアウトとは一致しない。
- **ダウンスケール係数なし（失うものは無い）**: AE 版でもパラメーターは
  無倍率で読まれる（Pen Width は描画画素そのもの）ため、YMM4 の
  フル解像度処理は AE のフル解像度レンダーと一致する。半解像度の作業
  フィールドはエフェクト内部の間引きで、両ホストで同じに働く。
- **透明画素の隠れた色**: コアの暗さフィールドは straight な色を
  アルファで重み付けせずに読むため、AE では完全透明画素の隠れた色が
  フィールドに効く。YMM4 からは premultiplied で渡るため隠れた色は
  復元できず黒（最大の暗さ）として読まれ、完全透明画素の近傍では
  線の配置が AE と変わり得る。不透明な素材では起きない。出力アルファは
  入力の素通し（AE 版と同じ）。
- **部分描画なし**: AE 版は SmartRender の部分チェックアウト（全体を
  描いて切り出す）を持つ。YMM4 はフレーム全体を渡すため、この ABI は
  フルフレーム専用で、出力は `effect::render` とビット単位で一致する。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p sketchlines_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/30_sketchlines/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/30_sketchlines/ymm4 -c Release
```

ビルド後、`SketchLinesYmm4.dll` と `sketchlines_ffi.dll` が
`$(YMM4DirPath)user\plugin\SketchLinesYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\SketchLinesYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「SketchLines」が出る。全パラメーターがキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
  貪欲な線成長は逐次処理で、このシリーズでは重い部類
  （1080p の既定レンダーは開発 VM の FFI テスト実測で 1 秒未満）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\SketchLinesYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特にアイテムがフレーム全体でない場合のレイアウトと、透明部分を含む
  素材での線の配置は実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
