using System.Numerics;
using System.Runtime.InteropServices;
using Vortice.DCommon;
using Vortice.Direct2D1;
using Vortice.Direct2D1.Effects;
using Vortice.DXGI;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Player.Video;

namespace StepPrintYmm4;

/// <summary>
/// ステップグリッド（コア effect.rs の grid_start / base_frame /
/// window_frames の C# 移植）。窓の選択は AE 版でも呼び出し側（PreRender）
/// の仕事で、コアの公開関数で計算する。ここでも同じ計算を再現し、
/// 選択したフレームを age 順に窓入口へ渡す。ジッターのハッシュは
/// 整数演算のみで決まるため、ビット単位で一致する。
/// </summary>
static class StepGrid
{
    /// <summary>コアの hash01（SplitMix64 系 finaliser、戻り値 [-1, 1)）。</summary>
    public static double Hash01(int seed, long k, int salt)
    {
        unchecked
        {
            ulong z = (ulong)seed * 0x9E3779B97F4A7C15UL
                    + (ulong)k * 0xBF58476D1CE4E5B9UL
                    + 0x94D049BB133111EBUL
                    + (ulong)salt * 0xD6E8FEB86659FD93UL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            z ^= z >> 31;
            return (z >> 11) * (2.0 / 9007199254740992.0) - 1.0;
        }
    }

    /// <summary>グリッドセル k の開始フレーム：k * Hold - Phase ＋ ジッター。</summary>
    public static long GridStart(int seed, float jitter, int hold, int phase, long k)
    {
        long start = k * hold - phase;
        if (jitter > 0f)
        {
            long range = (hold - 1) / 2;
            if (range > 0)
                start += (long)Math.Round((double)jitter * range * Hash01(seed, k, 0), MidpointRounding.ToEven);
        }
        return start;
    }

    /// <summary>タイムライン frame の保持フレーム（基準コマ）。0 未満にはならない。</summary>
    public static long BaseFrame(int seed, float jitter, int hold, int phase, long frame)
    {
        // frame, phase はどちらも 0 以上なので、通常の除算が Euclidean 除算と一致する。
        long k = (frame + phase) / hold;
        foreach (long i in new[] { k + 1, k, k - 1 })
        {
            long start = GridStart(seed, jitter, hold, phase, i);
            if (start <= frame) return Math.Max(start, 0);
        }
        return 0;
    }

    /// <summary>窓のフレーム番号列（若い順、負のフレームは落とす）。</summary>
    public static List<int> WindowFrames(int seed, float jitter, int hold, int shutter, int phase, int frame)
    {
        long b = BaseFrame(seed, jitter, hold, phase, frame);
        var list = new List<int>();
        for (long age = 0; age < shutter; age++)
        {
            long g = b - age;
            if (g >= 0) list.Add((int)g);
        }
        return list;
    }
}

/// <summary>
/// 1 フレームの流れ（SpectralProcessor と同じ確立した手順に、時間方向の
/// 追加分を載せたもの）:
///   入力 ID2D1Image → 自前の Target ビットマップ（B8G8R8A8_UNorm /
///   premultiplied）へ描画 → CpuRead ビットマップへコピーして Map
///   （Pitch を守って行ごとに詰め直し）→ 入力フレームをキャッシュへ記録
///   → 窓を選択し、キャッシュに基準コマがあれば窓入口
///   （stepprint_ffi の onmk_stepprint_process_window）、無ければ
///   単一フレーム入口（レガシー意味論）→ 結果ビットマップへ
///   CopyFromMemory → AffineTransform2D で元の左上へ平行移動して出力。
/// ネイティブ側の失敗（DLL 不在・ABI 不一致・エラーコード）では入力を
/// そのまま出す（素通し）。
///
/// フレームキャッシュについて（正直な仕様）: AE 版は PreRender で入力
/// レイヤーを窓の各時刻にチェックアウトするため、シークしても常に正確。
/// YMM4 のプロセッサには過去フレームを遡って取得する手段がないので、
/// ここでは Update を通過した入力フレームを最大 64 枚まで保持し、窓は
/// その範囲で組む。シーク直後などキャッシュに無いフレームは「供給
/// できなかったフレーム」として読み飛ばされ（基準コマ自体が無い場合は
/// 単一フレーム入口のレガシー意味論に落ちる）、連続再生・書き出しの
/// ようにフレームが順に流れる状況ではキャッシュが温まって正確になる。
/// これは元の YMM4 版 Sa_stepprint（内部リングバッファ方式）と同じ
/// 割り切りである。窓の最古フレームは最大で frame - 46（Hold 24 +
/// Shutter 24 の最悪ケース）まで遡るため、容量 64 で連続再生時は
/// 常に全窓が揃う。
/// </summary>
public sealed class StepPrintProcessor : IVideoEffectProcessor
{
    const int FormatBgra8Premult = 0; // stepprint_ffi の ONMK_FORMAT_BGRA8_PREMULT
    const int CacheCapacity = 64;

    readonly IGraphicsDevicesAndContext devices;
    readonly StepPrintEffect item;
    readonly AffineTransform2D wrapper;
    ID2D1Image? input;

    ID2D1Bitmap1? target, readback, result;
    int bmpW, bmpH;
    byte[] buffer = [];

    /// <summary>入力フレームのキャッシュ（フレーム番号 → タイトストライドの BGRA8 コピー）</summary>
    readonly Dictionary<int, byte[]> frameCache = [];
    readonly Queue<int> frameCacheOrder = [];
    int frameCacheW, frameCacheH;

    /// <summary>ABI の事前確認が済んでいるか（DLL 不在・版違いなら恒久的に素通し）</summary>
    bool nativeChecked, nativeOk;

    public ID2D1Image Output { get; }

    public StepPrintProcessor(IGraphicsDevicesAndContext devices, StepPrintEffect item)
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
                && NativeMethods.StepPrintParamCount() == NativeMethods.ExpectedParamCount;
            if (!nativeOk) Log("stepprint_ffi.dll の ABI 版またはパラメーター数が一致しません");
        }
        catch (Exception e)
        {
            Log($"stepprint_ffi.dll を読み込めません: {e.Message}", e);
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
        double[] @params =
        [
            item.HoldFrames.GetValue(frame, len, fps),
            item.ShutterFrames.GetValue(frame, len, fps),
            (double)(int)item.Method,
            (double)(int)item.BlendMode,
            (double)(int)item.StackOrder,
            item.Decay.GetValue(frame, len, fps),
            item.PhaseOffset.GetValue(frame, len, fps),
            item.Jitter.GetValue(frame, len, fps),
            item.Seed.GetValue(frame, len, fps),
            item.Threshold.GetValue(frame, len, fps),
            (double)(int)item.ThresholdTarget,
            item.ThresholdSoftness.GetValue(frame, len, fps),
            item.ShakePosition.GetValue(frame, len, fps),
            item.ShakeRotation.GetValue(frame, len, fps),
            item.ShakeZoom.GetValue(frame, len, fps),
            // 追加スロット: アイテム内フレーム番号。基準コマ判定と
            // シェイクのハッシュに使う（AE 版の frame_of に相当）。
            (double)frame,
        ];

        // 入力フレームをキャッシュへ記録してから窓を組む
        // （現在のフレーム自体が基準コマになる場合があるため）。
        RecordFrame(frame, frameBytes, w, h);

        // 窓の選択はコアの公開関数（window_frames）の移植で、
        // ネイティブ境界と同じクランプを通した値を使う。
        int hold = Math.Clamp((int)@params[0], 1, 24);
        int shutter = Math.Clamp((int)@params[1], 1, 24);
        int phase = Math.Clamp((int)@params[6], 0, 23);
        int seed = Math.Clamp((int)@params[8], 0, 9999);
        float jitter = (float)(@params[7] / 100.0);
        var window = StepGrid.WindowFrames(seed, jitter, hold, shutter, phase, frame);

        int status;
        if (window.Count > 0 && frameCache.TryGetValue(window[0], out var baseBytes))
        {
            status = RenderWindow(baseBytes, window, stride, w, h, @params);
        }
        else
        {
            // 基準コマがキャッシュに無い（シーク直後など）:
            // 単一フレーム入口のレガシー意味論に落とす。現在の
            // フレームが基準コマなら単一窓として合成され、
            // そうでなければ素通しになる（AE 版レガシー経路と同じ）。
            fixed (byte* p = buffer)
            fixed (double* pp = @params)
            {
                status = NativeMethods.StepPrintProcess(p, stride, p, stride, w, h, FormatBgra8Premult, pp, (nuint)@params.Length);
            }
        }
        if (status != 0)
        {
            Log($"stepprint_ffi がエラーを返しました: {status}");
            return false;
        }

        fixed (byte* p = buffer) result!.CopyFromMemory((nint)p, stride);
        wrapper.SetInput(0, result, true);
        wrapper.TransformMatrix = Matrix3x2.CreateTranslation(left, top);
        return true;
    }

    /// <summary>
    /// 窓入口を呼ぶ。baseBytes は基準コマのキャッシュコピー、
    /// window[age] がキャッシュにあれば age の過去フレームとして渡し、
    /// 無い age は IntPtr.Zero（供給できなかったフレーム）にする。
    /// 出力は処理用バッファへ書く（基準コマのコピーとは別配列なので安全）。
    /// </summary>
    unsafe int RenderWindow(byte[] baseBytes, List<int> window, int stride, int w, int h, double[] @params)
    {
        var ptrs = new IntPtr[NativeMethods.MaxPastFrames];
        var strides = new int[NativeMethods.MaxPastFrames];
        var handles = new List<GCHandle>();
        try
        {
            for (int age = 1; age < window.Count && age <= NativeMethods.MaxPastFrames; age++)
            {
                if (frameCache.TryGetValue(window[age], out var pastBytes))
                {
                    var handle = GCHandle.Alloc(pastBytes, GCHandleType.Pinned);
                    handles.Add(handle);
                    ptrs[age - 1] = handle.AddrOfPinnedObject();
                    strides[age - 1] = stride;
                }
            }
            fixed (byte* bp = baseBytes)
            fixed (byte* p = buffer)
            fixed (double* pp = @params)
            {
                return NativeMethods.StepPrintProcessWindow(bp, stride, ptrs, strides, p, stride, w, h, FormatBgra8Premult, pp, (nuint)@params.Length);
            }
        }
        finally
        {
            foreach (var handle in handles) handle.Free();
        }
    }

    /// <summary>現在の入力フレーム（buffer の先頭 frameBytes）をキャッシュへ記録する。</summary>
    void RecordFrame(int frame, int frameBytes, int w, int h)
    {
        if (w != frameCacheW || h != frameCacheH)
        {
            frameCache.Clear();
            frameCacheOrder.Clear();
            (frameCacheW, frameCacheH) = (w, h);
        }
        if (!frameCache.ContainsKey(frame))
        {
            frameCacheOrder.Enqueue(frame);
            while (frameCacheOrder.Count > CacheCapacity)
                frameCache.Remove(frameCacheOrder.Dequeue());
        }
        var copy = new byte[frameBytes];
        Array.Copy(buffer, copy, frameBytes);
        frameCache[frame] = copy;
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
        System.Diagnostics.Debug.WriteLine($"[StepPrintYmm4] {message}");
        try
        {
            if (e is null) YukkuriMovieMaker.Commons.Log.Default.Write($"[StepPrintYmm4] {message}");
            else YukkuriMovieMaker.Commons.Log.Default.Write($"[StepPrintYmm4] {message}", e);
        }
        catch { /* ログ基盤が無い環境では無視 */ }
    }

    public void Dispose()
    {
        wrapper.SetInput(0, null, true);
        Output.Dispose();
        wrapper.Dispose();
        target?.Dispose(); readback?.Dispose(); result?.Dispose();
        frameCache.Clear();
        frameCacheOrder.Clear();
    }
}
