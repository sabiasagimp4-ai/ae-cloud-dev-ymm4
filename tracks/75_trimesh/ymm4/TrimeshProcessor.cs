using System.Numerics;
using Vortice.DCommon;
using Vortice.Direct2D1;
using Vortice.Direct2D1.Effects;
using Vortice.DXGI;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Player.Video;

namespace TrimeshYmm4;

/// <summary>
/// 1 フレームの流れ（SpectralProcessor と同じ確立した手順）:
///   入力 ID2D1Image → 自前の Target ビットマップ（B8G8R8A8_UNorm / premultiplied）へ描画
///   → CpuRead ビットマップへコピーして Map（Pitch を守って行ごとに詰め直し）
///   → trimesh_ffi.dll をプロセス内で呼ぶ
///   → 結果ビットマップへ CopyFromMemory → AffineTransform2D で元の左上へ平行移動して出力。
/// ネイティブ側の失敗（DLL 不在・ABI 不一致・エラーコード）では入力をそのまま出す（素通し）。
/// パラメーターは AE 版の順序（Triangle Count / Detail / Edge Importance /
/// Luminance Importance / Color Importance / Uniform / Random / Color Space /
/// Output / Wire Color / Random Seed / Amount）のまま渡す。
/// メッシュはフレーム全体から組む（AE 版のレイヤー全体チェックアウトと同じ）。
/// 候補点の格子はアイテムフレームの左上が原点になる（AE 版のレイヤー座標固定とは、
/// アイテムがフレーム全体でない場合に位相が異なる。trimesh_ffi の README 参照）。
/// </summary>
public sealed class TrimeshProcessor : IVideoEffectProcessor
{
    const int FormatBgra8Premult = 0; // trimesh_ffi の ONMK_FORMAT_BGRA8_PREMULT

    readonly IGraphicsDevicesAndContext devices;
    readonly TrimeshEffect item;
    readonly AffineTransform2D wrapper;
    ID2D1Image? input;

    ID2D1Bitmap1? target, readback, result;
    int bmpW, bmpH;
    byte[] buffer = [];

    // 直前に計算したフレームの入力とパラメーター。両方とも同じなら result をそのまま使う
    // （静止画・立ち絵や一時停止中に、毎フレーム同じ計算を繰り返さない）
    byte[] source = [];
    double[] lastParams = [];
    bool cached;

    /// <summary>ABI の事前確認が済んでいるか（DLL 不在・版違いなら恒久的に素通し）</summary>
    bool nativeChecked, nativeOk;

    public ID2D1Image Output { get; }

    public TrimeshProcessor(IGraphicsDevicesAndContext devices, TrimeshEffect item)
    {
        this.devices = devices;
        this.item = item;
        wrapper = new AffineTransform2D(devices.DeviceContext);
        Output = wrapper.Output;
    }

    public void SetInput(ID2D1Image? input)
    {
        this.input = input;
        Passthrough();
    }

    public void ClearInput()
    {
        input = null;
        wrapper.SetInput(0, null, true);
    }

    void Passthrough()
    {
        wrapper.SetInput(0, input, true);
        wrapper.TransformMatrix = Matrix3x2.Identity;
    }

    public DrawDescription Update(EffectDescription effectDescription)
    {
        try
        {
            if (input is null || !CheckNative() || !RenderFrame(effectDescription))
                Passthrough();
        }
        catch (Exception e)
        {
            Log($"描画エラー: {e.Message}", e);
            Passthrough();
        }
        return effectDescription.DrawDescription;
    }

    /// <summary>DLL の存在と ABI 版・パラメーター数を一度だけ確認する。</summary>
    bool CheckNative()
    {
        if (nativeChecked) return nativeOk;
        nativeChecked = true;
        try
        {
            nativeOk = NativeMethods.AbiVersion() == NativeMethods.ExpectedAbiVersion
                && NativeMethods.TrimeshParamCount() == NativeMethods.ExpectedParamCount;
            if (!nativeOk) Log("trimesh_ffi.dll の ABI 版またはパラメーター数が一致しません");
        }
        catch (Exception e)
        {
            Log($"trimesh_ffi.dll を読み込めません: {e.Message}", e);
            nativeOk = false;
        }
        return nativeOk;
    }

    unsafe bool RenderFrame(EffectDescription d)
    {
        var dc = devices.DeviceContext;
        if (!TryGetBounds(dc, input!, out int left, out int top, out int w, out int h)) return false;
        EnsureBitmaps(dc, w, h);

        // 入力を自前のビットマップへ（左上が (left, top) になるようにずらす）
        var oldTarget = dc.Target;
        var oldTransform = dc.Transform;
        dc.Target = target;
        dc.Transform = Matrix3x2.CreateTranslation(-left, -top);
        dc.BeginDraw();
        SharpGen.Runtime.Result hr;
        try
        {
            dc.Clear(null);
            dc.DrawImage(input!, InterpolationMode.NearestNeighbor, CompositeMode.SourceCopy);
        }
        finally
        {
            hr = dc.EndDraw();
            dc.Transform = oldTransform;
            dc.Target = oldTarget;
            oldTarget?.Dispose();
        }
        hr.CheckError();

        readback!.CopyFromBitmap(target!);
        int stride = w * 4;
        int frameBytes = stride * h;
        if (buffer.Length < frameBytes) buffer = new byte[frameBytes];
        var map = readback.Map(MapOptions.Read);
        try
        {
            fixed (byte* dst = buffer)
            {
                for (int y = 0; y < h; y++)
                    Buffer.MemoryCopy((byte*)map.Bits + (long)y * map.Pitch, dst + (long)y * stride, stride, stride);
            }
        }
        finally { readback.Unmap(); }

        int frame = d.ItemPosition.Frame, len = d.ItemDuration.Frame, fps = d.FPS;
        var wire = item.WireColor;
        double[] @params =
        [
            item.TriangleCount.GetValue(frame, len, fps),
            item.Detail.GetValue(frame, len, fps),
            item.EdgeImportance.GetValue(frame, len, fps),
            item.LuminanceImportance.GetValue(frame, len, fps),
            item.ColorImportance.GetValue(frame, len, fps),
            item.Uniform.GetValue(frame, len, fps),
            item.Random.GetValue(frame, len, fps),
            (double)item.ColorSpace,
            (double)item.Output,
            wire.R / 255.0, wire.G / 255.0, wire.B / 255.0,
            item.RandomSeed.GetValue(frame, len, fps),
            item.Amount.GetValue(frame, len, fps),
        ];
        if (cached
            && @params.AsSpan().SequenceEqual(lastParams)
            && buffer.AsSpan(0, frameBytes).SequenceEqual(source.AsSpan(0, frameBytes)))
        {
            wrapper.SetInput(0, result, true);
            wrapper.TransformMatrix = Matrix3x2.CreateTranslation(left, top);
            return true;
        }
        cached = false;
        (source, buffer) = (buffer, source);
        if (buffer.Length < frameBytes) buffer = new byte[frameBytes];

        int status;
        fixed (byte* src = source)
        fixed (byte* dst = buffer)
        fixed (double* pp = @params)
        {
            status = NativeMethods.TrimeshProcess(src, stride, dst, stride, w, h, FormatBgra8Premult, pp, (nuint)@params.Length);
        }
        if (status != 0)
        {
            Log($"trimesh_ffi がエラーを返しました: {status}");
            return false;
        }

        fixed (byte* p = buffer) result!.CopyFromMemory((nint)p, stride);
        lastParams = @params;
        cached = true;
        wrapper.SetInput(0, result, true);
        wrapper.TransformMatrix = Matrix3x2.CreateTranslation(left, top);
        return true;
    }

    void EnsureBitmaps(ID2D1DeviceContext dc, int w, int h)
    {
        if (target is not null && bmpW == w && bmpH == h) return;
        target?.Dispose(); readback?.Dispose(); result?.Dispose();
        var pf = new PixelFormat(Format.B8G8R8A8_UNorm, Vortice.DCommon.AlphaMode.Premultiplied);
        var size = new Vortice.Mathematics.SizeI(w, h);
        target = dc.CreateBitmap(size, 0, 0, new BitmapProperties1(pf, 96, 96, BitmapOptions.Target));
        readback = dc.CreateBitmap(size, 0, 0, new BitmapProperties1(pf, 96, 96, BitmapOptions.CpuRead | BitmapOptions.CannotDraw));
        result = dc.CreateBitmap(size, 0, 0, new BitmapProperties1(pf, 96, 96, BitmapOptions.None));
        (bmpW, bmpH) = (w, h);
        cached = false;
    }

    static bool TryGetBounds(ID2D1DeviceContext dc, ID2D1Image image, out int left, out int top, out int width, out int height)
    {
        left = top = width = height = 0;
        var b = dc.GetImageLocalBounds(image);
        float limit = Math.Min(8192, dc.MaximumBitmapSize / 2f);
        float l = Math.Max(b.Left, -limit), t = Math.Max(b.Top, -limit);
        float r = Math.Min(b.Right, limit), btm = Math.Min(b.Bottom, limit);
        if (float.IsNaN(l) || float.IsNaN(t) || float.IsNaN(r) || float.IsNaN(btm) || !(r > l && btm > t)) return false;
        left = (int)MathF.Floor(l);
        top = (int)MathF.Floor(t);
        width = (int)MathF.Ceiling(r) - left;
        height = (int)MathF.Ceiling(btm) - top;
        return width > 0 && height > 0;
    }

    static void Log(string message, Exception? e = null)
    {
        System.Diagnostics.Debug.WriteLine($"[TrimeshYmm4] {message}");
        try
        {
            if (e is null) YukkuriMovieMaker.Commons.Log.Default.Write($"[TrimeshYmm4] {message}");
            else YukkuriMovieMaker.Commons.Log.Default.Write($"[TrimeshYmm4] {message}", e);
        }
        catch { /* ログ基盤が無い環境では無視 */ }
    }

    public void Dispose()
    {
        wrapper.SetInput(0, null, true);
        Output.Dispose();
        wrapper.Dispose();
        target?.Dispose(); readback?.Dispose(); result?.Dispose();
    }
}
