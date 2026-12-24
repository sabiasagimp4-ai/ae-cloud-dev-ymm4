using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace SaHatchingYmm4;

/// <summary>hatching_ffi.dll P/Invoke declarations (see crates/hatching_ffi/README.md).</summary>
internal static partial class NativeMethods
{
    internal const string LibraryName = "hatching_ffi";
    internal const uint ExpectedAbiVersion = 1;
    internal const nuint ExpectedParamCount = 4;

    static NativeMethods()
    {
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, _) =>
        {
            if (name != LibraryName) return IntPtr.Zero;
            var dir = Path.GetDirectoryName(assembly.Location);
            if (dir is null) return IntPtr.Zero;
            return NativeLibrary.TryLoad(Path.Combine(dir, "hatching_ffi.dll"), out var handle) ? handle : IntPtr.Zero;
        });
    }

    [DllImport(LibraryName, EntryPoint = "onmk_abi_version", CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint AbiVersion();

    [DllImport(LibraryName, EntryPoint = "onmk_hatching_param_count", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint HatchingParamCount();

    /// <summary>Format 0 is premultiplied BGRA8; 1 is premultiplied RGBA32F.</summary>
    [DllImport(LibraryName, EntryPoint = "onmk_hatching_process", CallingConvention = CallingConvention.Cdecl)]
    internal static extern unsafe int HatchingProcess(
        byte* inPtr, int inStride,
        byte* outPtr, int outStride,
        int width, int height, int format,
        double* @params, nuint paramsLength);
}
