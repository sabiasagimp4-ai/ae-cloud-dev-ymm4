using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace ChannelKuwaharaYmm4;

/// <summary>
/// channel_kuwahara_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/channel_kuwahara_ffi/README.md。パラメーターは AE 版と
/// 同じ順序で f64 配列として渡す（色パラメーターは無いので全 8 スロット）：
/// [0]=Color Space, [1]=Size 1 (R/Y/L), [2]=Size 2 (G/Cb/a), [3]=Size 3 (B/Cr/b),
/// [4]=Size Scale (%), [5]=Window, [6]=Sharpness, [7]=View。
/// ポップアップは AE 版と同じ 1 始まりの値で渡す。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "channel_kuwahara_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数</summary>
    internal const nuint ExpectedParamCount = 9;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\ChannelKuwaharaYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "channel_kuwahara_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_channel_kuwahara_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint ChannelKuwaharaParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_channel_kuwahara_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int ChannelKuwaharaProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
