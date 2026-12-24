using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace AttractorYmm4;

/// <summary>
/// attractor_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/attractor_ffi/README.md。パラメーターは AE 版と同じ順序で
/// f64 配列として渡し、ポップアップは 1 始まりの値、ポイント（Center）は
/// X, Y の 2 スロットに展開する（全 15 スロット）：
/// [0]=Attractor, [1]=A, [2]=B, [3]=C, [4]=D, [5]=Center X (px),
/// [6]=Center Y (px), [7]=Scale, [8]=Rotate Flow (度), [9]=Steps,
/// [10]=Step Size, [11]=Modulate By, [12]=Modulation, [13]=Output, [14]=Amount。
/// Center はプロセッサ側で「アイテムフレームに対する割合（%）」から
/// フレーム画素座標へ変換して渡す。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "attractor_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数（ポイントを展開した数）</summary>
    internal const nuint ExpectedParamCount = 15;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\AttractorYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "attractor_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_attractor_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint AttractorParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_attractor_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int AttractorProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
