# Sa_fieldline for YMM4（ネイティブ方式）

Track 76 Sa_fieldline（画像のエッジから作った方向場に沿って絵を梳く
フローフィールド移流。シルエットの引き伸ばし、フローグロー、LIC 線画も
同じ場で駆動する）を YMM4（ゆっくりMovieMaker4）の映像エフェクトとして
動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、
`fieldline_ffi.dll`（`crates/fieldline_ffi` の C ABI）をプロセス内で
直接呼ぶ。.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も
.aex も ワーカー プロセスも使わない。構成は Track 16 Spectral /
Track 49 XDoG の YMM4 版と同一パターン。

Sa_fieldline は元々著者自身の YMM4 エフェクト Sa_FieldLine（C# + HLSL）で、
Track 76 で AE へ移植された。本プラグインはその AE 移植のコアを
そのまま使う往復であり、数式の正本は AE 側の `effect.rs`（原典の
プロセッサ／シェーダから起こしたもの）。原典 YMM4 バイナリとの
ビット一致は謳わない（原典は量子化テクスチャ上で大域統計を計算するが、
移植は直接 f64 統計に置き換えている。トラック README 参照）。

## 構成

| ファイル | 内容 |
|---|---|
| `FieldlineEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Strength / Radius / Flow Length / Curvature / Swirl / Attract / Edge Threshold / Smoothness / Detail Scale / Stretch / Stretch Gate / Stretch Width / Stretch Pick / Stretch Swirl / Stretch Decay / Stretch Jitter / Line Draw / Line Grain / Line Density / Glow / Shade / Chroma / Preserve Original / Steps） |
| `FieldlineProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `FieldlineYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/fieldline_ffi/` | Rust 側。ABI の正典はそちらの README |

パラメーターは全てスライダー（色・ポップアップ・ポイントなし）なので、
全て `Animation` でキーフレーム対応し、ネイティブへは AE 版の
パラメーター順にそのまま渡す（全 24 スロット、変換なし）。

## AE 版との仕様差

- **ダウンスケール係数なし**: AE 版は Radius / Flow Length /
  Stretch Width / Stretch Pick / Line Grain がダウンスケール倍率
  （`ds`、両軸の平均）で拡縮される。YMM4 は常時フル解像度で処理する
  ため無倍率で効く。長さの効きは AE のプレビュー（低解像度）とは
  違うが、AE のフル解像度レンダーとは一致する。Steps は個数なので
  AE でも拡縮されない。
- **場はアイテムフレーム全体から決まる**: 方向場はフレーム全体の
  統計（大域 RMS と平均）から作られる。AE 版はレイヤー全体を
  チェックアウトして全体レンダから切り取るため、レイヤー全体が
  統計の母集団になる。YMM4 版はアイテムフレームが母集団になるので、
  AE で「レイヤーの一部だけが見えている」構図とは場が変わりうる。
  フレーム全体がレイヤー全体と一致する場合はビット単位で一致する。
- **Line Grain の既定値**: AE の float スライダ既定値は f32 の
  `dephault` を経由するため、Line Grain = 1.4 は AE ホストでは
  1.399999976158142 として届く。YMM4 版も既定値をその値に合わせ、
  未操作時の描画が AE 版（未操作）とビット単位で一致するように
  してある。ユーザーが値を触れば、その値は f64 のまま正確に渡る
  （AE の明示設定と同じ）。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p fieldline_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/76_fieldline/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/76_fieldline/ymm4 -c Release
```

ビルド後、`FieldlineYmm4.dll` と `fieldline_ffi.dll` が
`$(YMM4DirPath)user\plugin\FieldlineYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\FieldlineYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_fieldline」が出る。パラメーターは全てキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
  **重い部類**：既定値でも歩行が支配的で、AE 版ネイティブプレビューの
  実測では 1920×1080 が user 約 56 秒（開発 VM・共有 1.5 CPU）。
  Line Draw + Glow を入れるとポストの歩行が原典定数のまま
  約 824 歩/画素になり、同条件で約 600 秒。実機の CPU では
  もっと速いが、プレビュー再生でリアルタイムに乗る効果ではない。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\FieldlineYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Line Grain の既定値表示（1.40 と表示される想定）、Steps の
  整数スライダの丸め、アイテムがフレーム全体でない場合の場の
  効き（フレーム全体統計の仕様差）は実機で初確認になる。
  原典 Sa_FieldLine との見た目の直接比較も実機側の課題として残る。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
