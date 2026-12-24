using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace SaCsinvertYmm4;

/// <summary>
/// csinvert_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/csinvert_ffi/README.md。パラメーターは AE 版と同じ順序で
/// f64 配列として渡し、ポップアップは AE の 1 始まりの値、チェックボックスは
/// 0 / 1、Mix は % のまま（全 5 スロット）：
/// [0]=Color Space, [1]=Invert Channel 1, [2]=Invert Channel 2,
/// [3]=Invert Channel 3, [4]=Mix（%）。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "csinvert_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数</summary>
    internal const nuint ExpectedParamCount = 8;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\SaCsinvertYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "csinvert_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_csinvert_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint CsinvertParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_csinvert_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int CsinvertProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
