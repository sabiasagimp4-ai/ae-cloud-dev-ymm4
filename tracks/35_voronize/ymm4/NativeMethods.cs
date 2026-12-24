using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace VoronizeYmm4;

/// <summary>
/// voronize_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/voronize_ffi/README.md。パラメーターは AE 版と同じ順序で
/// f64 配列として渡す（全 26 スロット。AE 版の Map Layer はレイヤー参照のため
/// スロットが無く、密度マップは常にフレーム自身になる）：
/// [0]=Cell Size (px), [1]=Independent Width/Height (0/1), [2]=Cell Width (px),
/// [3]=Cell Height (px), [4]=Jitter (%), [5]=Seed, [6]=Sample Mode (ポップアップ),
/// [7]=Density Mode (ポップアップ), [8]=Invert Map (0/1), [9]=Map Black Point (%),
/// [10]=Map White Point (%), [11]=Map Gamma, [12]=Density Strength (%),
/// [13]=Min Density (%), [14]=Edge Detect Gain, [15]=Show Outline (0/1),
/// [16]=Edge Width (px), [17..19]=Edge Color (R, G, B), [20]=Edge Opacity (%),
/// [21]=Hard Edge (0/1), [22]=Output Mode (ポップアップ), [23]=Amount (%),
/// [24]=Corner Smooth (%), [25]=Crop to Source Bounds (0/1)。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "voronize_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数</summary>
    internal const nuint ExpectedParamCount = 26;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\VoronizeYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "voronize_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_voronize_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint VoronizeParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_voronize_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int VoronizeProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
