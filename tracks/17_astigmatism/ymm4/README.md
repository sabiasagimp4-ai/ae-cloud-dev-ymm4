# Astigmatism for YMM4（ネイティブ方式）

Track 17 Astigmatism（非点収差レンズのサジタル／メリディオナル焦点分離：
フレームを中心の周りに極座標へ展開し、半径方向と角度方向の2つのブラーを
焦点リングの内側／外側で切り替える）を YMM4（ゆっくりMovieMaker4）の
映像エフェクトとして動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、
`astigmatism_ffi.dll`（`crates/astigmatism_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG の
YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `AstigmatismEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Amount / Focus / Blur / Center X / Center Y） |
| `AstigmatismProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `AstigmatismYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/astigmatism_ffi/` | Rust 側。ABI の正典はそちらの README |

全パラメーターがスカラー（`Animation`）でキーフレーム対応。
ネイティブへは AE 版のパラメーター順に渡す（全 5 スロット。
色・ポイントの展開は無い）。

## AE 版との仕様差

- **Center の表現**: AE 版はレイヤー寸法に対する割合（%）の 2 スカラーで、
  有効範囲はフレーム外（−1000〜2000%）まで届く。YMM4 版も同じ % をそのまま
  保持・受け渡しするため、フレーム外中心も含めて AE 版と同等に指定できる。
  ただし % の基準はアイテムフレームの幅・高さになる（AE 版はレイヤー基準）。
  アイテムがフレーム全体でない場合、中心位置と極座標の母集団が AE 版と異なる。
- **ダウンスケール係数の違いなし**: このエフェクトの σ は極座標サンプル単位で、
  AE 版でもダウンスケール倍率で拡縮されない。YMM4 は常時フル解像度で処理する
  ため、AE のフル解像度レンダーと一致する（AE の低解像度プレビューは入力自体が
  縮小される分だけ絵が違う）。
- **部分描画なし**: AE 版はレイヤー全体を要求し、部分レンダーを全体からの
  切り出しにしている。YMM4 はフレーム全体を渡すため、この ABI はフルフレーム
  専用で、出力は `effect::render` とビット単位で一致する
  （premultiplied 空間での比較。astigmatism_ffi の README 参照）。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p astigmatism_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/17_astigmatism/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/17_astigmatism/ymm4 -c Release
```

ビルド後、`AstigmatismYmm4.dll` と `astigmatism_ffi.dll` が
`$(YMM4DirPath)user\plugin\AstigmatismYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\AstigmatismYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Astigmatism」が出る。全パラメーターがキーフレーム対応。
- 計算は GPU（wgpu / Vulkan）で行う。480×270 以下のフレーム、GPU が使えない環境、
  GPU がエラーを返したときは自動で CPU 計算になる（環境変数 `ONMK_NO_GPU` で常に CPU）。
  最初の 1 フレームだけは GPU の準備で 0.1〜0.4 秒ほどかかる。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
  極座標展開（角度 1440 サンプル）を含む全体処理のため、1080p では
  1 フレームに数秒かかることがある（コア自体の性質で、AE 版も同じ）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\AstigmatismYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Center X / Y のフレーム外指定の効きと、アイテムがフレーム全体でない
  場合の中心位置・ボケの出方は実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
