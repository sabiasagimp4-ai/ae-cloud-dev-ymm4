using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace RepeatYmm4;

/// <summary>
/// repeat_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/repeat_ffi/README.md。パラメーターは AE 版と同じ順序で
/// f64 配列として渡し、ポイント（Anchor）は X, Y の 2 スロットに展開する
/// （全 11 スロット）：
/// [0]=Copies, [1]=Offset X (px), [2]=Offset Y (px), [3]=Rotation (°),
/// [4]=Scale (%), [5]=Anchor X (px), [6]=Anchor Y (px),
/// [7]=Start Opacity (%), [8]=End Opacity (%),
/// [9]=Stacking（1 始まり）, [10]=Sampling（1 始まり）。
/// Anchor はプロセッサ側で「アイテムフレームに対する割合（%）」から
/// フレーム画素座標へ変換して渡す。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "repeat_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数（ポイントを展開した数）</summary>
    internal const nuint ExpectedParamCount = 11;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\RepeatYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "repeat_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_repeat_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint RepeatParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_repeat_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int RepeatProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
