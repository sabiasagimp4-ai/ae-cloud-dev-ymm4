using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace StepPrintYmm4;

/// <summary>
/// stepprint_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/stepprint_ffi/README.md。パラメーターは AE 版と同じ
/// 順序で f64 配列として渡し、末尾にタイムラインのフレーム番号を追加する
/// （全 16 スロット、色・ポイントは無いので展開なし）：
/// [0]=Hold Frames, [1]=Shutter Frames, [2]=Method, [3]=Blend Mode,
/// [4]=Stack Order, [5]=Decay（%）, [6]=Phase Offset, [7]=Jitter（%）,
/// [8]=Seed, [9]=Threshold（%）, [10]=Threshold Target,
/// [11]=Threshold Softness（%）, [12]=Shake Position, [13]=Shake Rotation,
/// [14]=Shake Zoom（%）, [15]=Frame（追加スロット）。
/// 本トラックには ABI 追加の窓入口（onmk_stepprint_process_window）がある。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "stepprint_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数</summary>
    internal const nuint ExpectedParamCount = 16;

    /// <summary>窓入口が受け取る過去フレーム数（age 1〜23）</summary>
    internal const int MaxPastFrames = 23;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\StepPrintYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "stepprint_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_stepprint_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint StepPrintParamCount();

    /// <summary>
    /// 単一フレーム処理（AE 版レガシー Render 経路の再現）。inPtr と outPtr に
    /// 同じバッファを渡してよい（インプレース可）。フレームスロットのフレームが
    /// 基準コマでない場合は入力が無変換でコピーされる（素通し）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_stepprint_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int StepPrintProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);

    /// <summary>
    /// 窓入口（本トラックの ABI 追加）。basePtr が窓の最若フレーム（基準コマ）、
    /// pastPtrs / pastStrides は age 1〜23 の並行配列で、IntPtr.Zero の age は
    /// 「供給できなかったフレーム」として読み飛ばされる。全フレームが同じ
    /// width / height / format を共有する。出力は basePtr と同じバッファでもよい
    /// （ネイティブ側は全入力をデコードしてから書く）。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_stepprint_process_window", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int StepPrintProcessWindow(
        byte* basePtr, int baseStride,
        IntPtr[] pastPtrs, int[] pastStrides,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
