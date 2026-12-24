using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace StipplingYmm4;

/// <summary>
/// stippling_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/stippling_ffi/README.md。パラメーターは AE 版と同じ順序で
/// f64 配列として渡す（色・ポイント・ポップアップは無いので AE パラメーター 5 個 = 全 5 スロット）：
/// [0]=Points, [1]=Edge Points, [2]=Dot Size, [3]=Contrast, [4]=Mix。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "stippling_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数</summary>
    internal const nuint ExpectedParamCount = 5;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\StipplingYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "stippling_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_stippling_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint StipplingParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_stippling_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int StipplingProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
