using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace StitchYmm4;

/// <summary>
/// stitch_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/stitch_ffi/README.md。パラメーターは AE 版と同じ順序で
/// f64 配列として渡し、色は R, G, B の 3 スロットに展開する（全 9 スロット）：
/// [0]=Stitch Size (px), [1]=Thread Thickness (%), [2]=Relief (%),
/// [3]=Top Strand Lift (%), [4..6]=Fabric Color RGB, [7]=Fabric Opacity (%),
/// [8]=Amount (%)。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "stitch_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数（色を展開した数）</summary>
    internal const nuint ExpectedParamCount = 9;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\StitchYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "stitch_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_stitch_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint StitchParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_stitch_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int StitchProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
