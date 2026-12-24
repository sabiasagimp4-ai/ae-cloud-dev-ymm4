# Abstraction for YMM4（ネイティブ方式）

Track 27 Abstraction（反復バイラテラルで平坦化し、チャンネルごとにずらした
ソフト量子化で階調をバンド化し、DoG の暗線を乗算合成するカートゥーン化
フィルター）を YMM4（ゆっくりMovieMaker4）の映像エフェクトとして動かす
プラグイン。描画の実体は AE 版と同一の Rust 実装で、`abstraction_ffi.dll`
（`crates/abstraction_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG の
YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `AbstractionEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Smooth / Quantize / Edge / Mix） |
| `AbstractionProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `AbstractionYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/abstraction_ffi/` | Rust 側。ABI の正典はそちらの README |

全パラメーターがスカラー（`Animation`）でキーフレーム対応。
ネイティブへは AE 版のパラメーター順に全 4 スロットを渡す
（色・ポイントのパラメーターは無いので展開はない）。
Smooth は AE 版では整数スライダーだが、こちらは `Animation` の補間で
小数になりうるため、ネイティブ側で 0 方向へ切り捨ててから使う。

## AE 版との仕様差

- **処理の母集団**: 平坦化（バイラテラル）と線（DoG）は全体像から計算する。
  AE 版はレイヤー全体をもらい、部分描画は全体の結果から切り出す。YMM4 版は
  アイテムのフレーム全体が母集団になる。近傍は局所的（半径 4 / σ 4）なので
  違いが出るのは主にアイテムの縁の周辺だけだが、原理としては AE の
  レイヤー基準とは母集団が異なる。
- **ダウンスケール係数なし（失うものも無い）**: コアの σ とバイラテラル
  半径は AE 版でも描画画素そのままで、縮小率で拡縮されない。YMM4 は常時
  フル解像度で処理するため、AE のフル解像度レンダーと一致する
  （AE の間引きプレビューで見た目が変わるのはレイヤー自体が小さいため）。
- **部分描画なし**: AE 版は SmartRender の部分チェックアウト（全体を
  計算して切り出す）を持つ。YMM4 はフレーム全体を渡すため、この ABI は
  フルフレーム専用で、出力は `effect::render` とビット単位で一致する
  （premultiplied 空間での比較。abstraction_ffi の README 参照）。
- **透明画素の隠れた色**: コアは色をアルファで重み付けせずに読むため、
  AE では完全に透明な画素の隠れた色も近傍の平坦化と線に効く。
  premultiplied 経由ではその色は復元できないため効かない
  （abstraction_ffi の README 参照）。可視画素は正確に一致する。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p abstraction_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/27_abstraction/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/27_abstraction/ymm4 -c Release
```

ビルド後、`AbstractionYmm4.dll` と `abstraction_ffi.dll` が
`$(YMM4DirPath)user\plugin\AbstractionYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\AbstractionYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Abstraction」が出る。全パラメーターがキーフレーム対応。
- 計算は GPU（wgpu / Vulkan）で行う。480×270 以下のフレーム、GPU が使えない環境、
  GPU がエラーを返したときは自動で CPU 計算になる（環境変数 `ONMK_NO_GPU` で常に CPU）。
  最初の 1 フレームだけは GPU の準備で 0.1〜0.4 秒ほどかかる。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
  1080p・既定値の実測は RTX 3060 で約 12 ms、CPU 計算（i7-13700KF）で約 300 ms。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\AbstractionYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Smooth の小数補間の効き（切り捨て）と、アイテムがフレーム全体でない
  場合の縁周辺の効きは実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
