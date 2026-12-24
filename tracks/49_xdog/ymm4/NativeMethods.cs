using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace XdogYmm4;

/// <summary>
/// xdog_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/xdog_ffi/README.md。パラメーターは AE 版と同じ順序で
/// f64 配列として渡し、色は R, G, B の 3 スロットに展開する（全 12 スロット）：
/// [0]=Line Scale, [1]=Sharpness, [2]=Threshold, [3]=Threshold Falloff,
/// [4..6]=Ink Color RGB, [7..9]=Paper Color RGB, [10]=Paper Opacity, [11]=Amount。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "xdog_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数（色を展開した数）</summary>
    internal const nuint ExpectedParamCount = 12;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\XdogYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "xdog_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_xdog_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint XdogParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_xdog_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int XdogProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
