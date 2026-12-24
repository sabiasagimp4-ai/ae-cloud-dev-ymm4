using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace DisplaceEdgeYmm4;

/// <summary>
/// displaceedge_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/displaceedge_ffi/README.md。パラメーターは AE 版と同じ順序で
/// f64 配列として渡す（全 21 スロット、色・ポイントは無いので展開なし）：
/// [0]=Detection Scale, [1]=Threshold, [2]=Contrast, [3]=Radius, [4]=Strength,
/// [5]=Turbulence（%）, [6]=Turbulence Detail, [7]=Swirl Size, [8]=Flow Speed（%）,
/// [9]=Dispersion（%）, [10]=Dispersion Steps, [11]=Warp Red（%）, [12]=Warp Blue（%）,
/// [13]=Warp Rotation, [14]=Iridescence（%）, [15]=Light Angle, [16]=Seed,
/// [17]=Phase, [18]=Output（ポップアップ値）, [19]=Sampling Quality（ポップアップ値）,
/// [20]=Frame（追加スロット: アイテム内フレーム番号）。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "displaceedge_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数</summary>
    internal const nuint ExpectedParamCount = 21;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\DisplaceEdgeYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "displaceedge_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_displaceedge_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint DisplaceEdgeParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_displaceedge_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int DisplaceEdgeProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
