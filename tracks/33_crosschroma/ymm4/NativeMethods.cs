using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace CrossChromaYmm4;

/// <summary>
/// crosschroma_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/crosschroma_ffi/README.md。パラメーターは AE 版と同じ順序で
/// f64 配列として渡す（色パラメーターは無いので 20 パラメーター = 20 スロット）：
/// [0]=Intensity, [1]=Angle, [2]=Steps, [3]=Routing, [4]=Driver R, [5]=Driver G,
/// [6]=Driver B, [7]=Edge Radius, [8]=Edge Gain, [9]=Edge Gamma, [10]=Modulation,
/// [11]=Mod R, [12]=Mod G, [13]=Mod B, [14]=Invert Modulation, [15]=Blur,
/// [16]=Morphology, [17]=Filter Radius, [18]=Iterations, [19]=Mix。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "crosschroma_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数</summary>
    internal const nuint ExpectedParamCount = 20;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\CrossChromaYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "crosschroma_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_crosschroma_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint CrossChromaParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_crosschroma_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int CrossChromaProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
