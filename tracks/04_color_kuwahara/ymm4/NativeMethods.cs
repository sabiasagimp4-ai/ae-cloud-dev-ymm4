using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace ColorKuwaharaYmm4;

/// <summary>
/// color_kuwahara_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/color_kuwahara_ffi/README.md。パラメーターは AE 版と
/// 同じ順序で f64 配列として渡す（色パラメーターは無いため展開なし、全 13 スロット）：
/// [0]=Size Scale(%), [1]=Red, [2]=Yellow, [3]=Green, [4]=Cyan, [5]=Blue,
/// [6]=Magenta, [7]=Gray (No Color)（いずれも px）, [8]=Color Threshold(%),
/// [9]=Size Smoothing(px), [10]=Sharpness, [11]=View（1 始まり）,
/// [12]=Window（1 始まり）。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "color_kuwahara_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数</summary>
    internal const nuint ExpectedParamCount = 14;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\ColorKuwaharaYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "color_kuwahara_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_color_kuwahara_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint ColorKuwaharaParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_color_kuwahara_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int ColorKuwaharaProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
