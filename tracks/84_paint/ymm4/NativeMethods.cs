using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace SaPaintYmm4;

/// <summary>
/// paint_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/paint_ffi/README.md。パラメーターは AE 版と同じ
/// 順序で f64 配列として渡す（色パラメーターは無いため AE の 7 個が
/// そのまま 7 スロット）：
/// [0]=Stroke Scale, [1]=Detail, [2]=Mix, [3]=Relief, [4]=Swirl,
/// [5]=Seed, [6]=Mode（ポップアップ値 1 始まり）。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "paint_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数</summary>
    internal const nuint ExpectedParamCount = 7;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\SaPaintYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "paint_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_paint_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint PaintParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_paint_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int PaintProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
