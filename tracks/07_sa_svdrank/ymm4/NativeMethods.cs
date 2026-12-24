using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace SvdrankYmm4;

/// <summary>
/// sa_svdrank_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/sa_svdrank_ffi/README.md。パラメーターは AE 版と同じ順序で
/// f64 配列として渡す（色パラメーターは無いので AE パラメーター 8 個 = 8 スロット）：
/// [0]=Rank Mode（1 始まり）, [1]=Rank, [2]=Energy %, [3]=Channels（1 始まり）,
/// [4]=Center（0/1）, [5]=View（1 始まり）, [6]=Mix %, [7]=Alpha（1 始まり）。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "sa_svdrank_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数</summary>
    internal const nuint ExpectedParamCount = 8;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\SvdrankYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "sa_svdrank_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_sa_svdrank_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint SvdrankParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_sa_svdrank_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int SvdrankProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
