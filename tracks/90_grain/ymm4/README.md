# Sa_grain for YMM4

`../crates/grain_ffi`（Rust、C ABI）をプロセス内で呼ぶ YMM4 の映像エフェクト。
エフェクト一覧の「加工」に出る。使い方は [../README.md](../README.md)。

```powershell
# リポジトリ直下（Windows）
cargo build --release -p grain_ffi
dotnet build tracks/90_grain/ymm4 -c Release -p:RustOutDir=$PWD\target\release\
```

- YMM4 の場所が `D:\YukkuriMovieMaker_v4_Lite\` と違うときは `-p:YMM4DirPath=...\` を付ける。
- ビルドすると `SaGrainYmm4.dll` と `grain_ffi.dll` が `user\plugin\SaGrainYmm4\` へコピーされる。
  YMM4 を閉じてから行うこと。コピーしないときは `-p:SkipYmm4Copy=true`。
- DLL が無い、版が違う、エラーが返ったときは、入力をそのまま表示する。
