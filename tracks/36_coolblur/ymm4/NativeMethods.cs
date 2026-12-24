using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace CoolBlurYmm4;

/// <summary>
/// coolblur_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/coolblur_ffi/README.md。パラメーターは AE 版と同じ順序で
/// f64 配列として渡す（全 30 スロット。ポイントは X, Y の 2 スロット＝フレーム
/// 画素座標、色は R, G, B の 3 スロットに展開。Depth Layer はレイヤー
/// パラメーターのためスロットなし）：
/// [0]=Focus Mode, [1]=Focus Center X (px), [2]=Focus Center Y (px),
/// [3]=Focus Width, [4]=Feather, [5]=Angle, [6]=Invert,
/// [7]=Focus Distance, [8]=Focus Range, [9]=Depth Feather, [10]=Max Radius,
/// [11]=Bokeh Edge (%), [12]=Highlight Boost (%), [13]=Highlight Threshold,
/// [14]=Bokeh Emphasis (%), [15]=Dispersion, [16]=Anamorphic Ratio,
/// [17]=Show Focus Map, [18]=Quality,
/// [19..21]=Disperse Color 1 (R,G,B), [22..24]=Disperse Color 2 (R,G,B),
/// [25..27]=Disperse Color 3 (R,G,B), [28]=Edge Repeat, [29]=Linear Light。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "coolblur_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数</summary>
    internal const nuint ExpectedParamCount = 30;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\CoolBlurYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "coolblur_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_coolblur_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint CoolBlurParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_coolblur_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int CoolBlurProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
