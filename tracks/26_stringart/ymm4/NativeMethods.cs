using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace StringArtYmm4;

/// <summary>
/// stringart_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/stringart_ffi/README.md。パラメーターは AE 版と同じ順序で
/// f64 配列として渡す（色・ポイントは無いので AE パラメーター 8 個 = 全 8 スロット）：
/// [0]=Lines, [1]=Pins, [2]=Opacity, [3]=Mix, [4]=Center X, [5]=Center Y,
/// [6]=Radius, [7]=Mode（ポップアップ値 1 = Full Frame / 2 = Circle）。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "stringart_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数</summary>
    internal const nuint ExpectedParamCount = 8;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\StringArtYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "stringart_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_stringart_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint StringartParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_stringart_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int StringartProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
