using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace FieldlineYmm4;

/// <summary>
/// fieldline_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/fieldline_ffi/README.md。パラメーターは AE 版と同じ順序で
/// f64 配列として渡す（全 24 スロット。色・ポップアップは無い）：
/// [0]=Strength (%), [1]=Radius (px), [2]=Flow Length (px), [3]=Curvature (%),
/// [4]=Swirl (%), [5]=Attract (%), [6]=Edge Threshold (%), [7]=Smoothness (%),
/// [8]=Detail Scale (%), [9]=Stretch (%), [10]=Stretch Gate (%),
/// [11]=Stretch Width (px), [12]=Stretch Pick (px), [13]=Stretch Swirl (%),
/// [14]=Stretch Decay (%), [15]=Stretch Jitter (%), [16]=Line Draw (%),
/// [17]=Line Grain (px), [18]=Line Density (%), [19]=Glow (%), [20]=Shade (%),
/// [21]=Chroma (%), [22]=Preserve Original (%), [23]=Steps。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "fieldline_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数</summary>
    internal const nuint ExpectedParamCount = 24;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\FieldlineYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "fieldline_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_fieldline_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint FieldlineParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_fieldline_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int FieldlineProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
