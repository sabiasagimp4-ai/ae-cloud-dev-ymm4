using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace InshouYmm4;

/// <summary>
/// sa_inshou_ffi.dll（Rust の effect.rs を C ABI 化した cdylib）への P/Invoke。
/// ABI の正典は crates/sa_inshou_ffi/README.md。パラメーターは AE 版と同じ順序で
/// f64 配列として渡す（全 16 スロット。末尾は AE パラメーターではない
/// フレーム番号の追加スロット）：
/// [0]=筆の大きさ, [1]=筆の長さ, [2]=密度, [3]=細部, [4]=輪郭に沿う,
/// [5]=角度, [6]=角度のばらつき, [7]=色の分割, [8]=明るさのばらつき,
/// [9]=シード, [10]=時間でシードを変える (0/1), [11]=保持フレーム数,
/// [12]=ミックス, [13]=色の平坦化, [14]=筆の質感, [15]=フレーム番号。
/// </summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "sa_inshou_ffi";

    /// <summary>このプラグインが想定する ABI バージョン</summary>
    internal const uint ExpectedAbiVersion = 1;

    /// <summary>このプラグインが渡す f64 スロット数（AE 15 個＋フレーム）</summary>
    internal const nuint ExpectedParamCount = 16;

    static NativeMethods()
    {
        // プラグインは YMM4 の user\plugin\InshouYmm4\ から読み込まれるため、
        // 隣に置いたネイティブ DLL を明示的に解決する。
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "sa_inshou_ffi.dll"), out var handle)
                ? handle
                : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_sa_inshou_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint InshouParamCount();

    /// <summary>
    /// 1 フレーム処理する。inPtr と outPtr に同じバッファを渡してよい（インプレース可）。
    /// format: 0 = BGRA8 premultiplied, 1 = RGBA32F premultiplied。戻り値 0 が成功。
    /// </summary>
    [DllImport(LibraryName, EntryPoint = "onmk_sa_inshou_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int InshouProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
