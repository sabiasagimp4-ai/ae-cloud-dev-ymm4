using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace StepPrintYmm4;

/// <summary>合成方式。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum StepPrintMethod
{
    [Display(Name = "Average")] Average = 1,
    [Display(Name = "Blend Modes")] BlendModes = 2,
    [Display(Name = "Absolute Difference")] AbsoluteDifference = 3,
}

/// <summary>ブレンドモード。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum StepPrintBlendMode
{
    [Display(Name = "Normal")] Normal = 1,
    [Display(Name = "Add")] Add = 2,
    [Display(Name = "Subtract")] Subtract = 3,
    [Display(Name = "Screen")] Screen = 4,
    [Display(Name = "Multiply")] Multiply = 5,
    [Display(Name = "Lighten")] Lighten = 6,
    [Display(Name = "Darken")] Darken = 7,
    [Display(Name = "Difference")] Difference = 8,
    [Display(Name = "Color Dodge")] ColorDodge = 9,
    [Display(Name = "Color Burn")] ColorBurn = 10,
    [Display(Name = "Overlay")] Overlay = 11,
    [Display(Name = "Soft Light")] SoftLight = 12,
    [Display(Name = "Hard Light")] HardLight = 13,
    [Display(Name = "Divide")] Divide = 14,
    [Display(Name = "Exclusion")] Exclusion = 15,
}

/// <summary>重ね順。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum StepPrintStackOrder
{
    [Display(Name = "Past on Top")] PastOnTop = 1,
    [Display(Name = "Base on Top")] BaseOnTop = 2,
}

/// <summary>しきい値マスクの対象。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum StepPrintThresholdTarget
{
    [Display(Name = "Bright")] Bright = 1,
    [Display(Name = "Dark")] Dark = 2,
}

/// <summary>
/// Track 37 StepPrint（ステッププリンティング：コマ保持＋シャッター合成）を
/// YMM4 で動かす映像エフェクト。描画は AE 版と同一の Rust 実装
/// （stepprint_ffi.dll）をプロセス内で直接呼ぶ。.aex のホスティングでは
/// ないため、ワーカー プロセスは使わない。表示名は元の YMM4 版エフェクト
/// Sa_stepprint と同じにした。パラメーターの名前・範囲・既定値は AE 版
/// （stepprint_plugin の lib.rs）と一致させる。ポップアップ 4 つは YMM4 の
/// 慣例に従いキーフレーム対象外のプロパティにする。
///
/// 時間方向のエフェクトなので、プロセッサは入力フレームのキャッシュを
/// 持ち、AE 版の多時刻チェックアウトに相当する窓を組み立てて窓入口を
/// 呼ぶ（StepPrintProcessor / stepprint_ffi の README 参照）。
/// </summary>
[VideoEffect("Sa_stepprint", ["加工"], ["stepprint", "ステッププリンティング", "コマ落とし", "シャッター", "ONMK"], isAviUtlSupported: false)]
public sealed class StepPrintEffect : VideoEffectBase
{
    const string Group = "Sa_stepprint";

    public override string Label => "Sa_stepprint";

    [Display(GroupName = Group, Name = "Hold Frames", Description = "保持するコマの間隔（ステップグリッドのセル幅）", Order = 0)]
    [AnimationSlider("F0", "", 1, 24)]
    public Animation HoldFrames { get; } = new(3, 1, 240);

    [Display(GroupName = Group, Name = "Shutter Frames", Description = "基準コマからさかのぼって合成するフレーム数", Order = 1)]
    [AnimationSlider("F0", "", 1, 24)]
    public Animation ShutterFrames { get; } = new(3, 1, 48);

    [Display(GroupName = Group, Name = "Method", Description = "窓の合成方式", Order = 2)]
    [EnumComboBox]
    public StepPrintMethod Method { get => method; set => Set(ref method, value); }
    StepPrintMethod method = StepPrintMethod.Average;

    [Display(GroupName = Group, Name = "Blend Mode", Description = "Blend Modes 方式（と Threshold 有効時の Average）で使うブレンドモード", Order = 3)]
    [EnumComboBox]
    public StepPrintBlendMode BlendMode { get => blendMode; set => Set(ref blendMode, value); }
    StepPrintBlendMode blendMode = StepPrintBlendMode.Add;

    [Display(GroupName = Group, Name = "Stack Order", Description = "Blend Modes 方式の重ね順", Order = 4)]
    [EnumComboBox]
    public StepPrintStackOrder StackOrder { get => stackOrder; set => Set(ref stackOrder, value); }
    StepPrintStackOrder stackOrder = StepPrintStackOrder.PastOnTop;

    [Display(GroupName = Group, Name = "Decay", Description = "古いフレームほど重みを落とす割合（(1-Decay)^age）", Order = 5)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Decay { get; } = new(0, 0, 100);

    [Display(GroupName = Group, Name = "Phase Offset", Description = "ステップグリッドの位相ずらし（フレーム数）", Order = 6)]
    [AnimationSlider("F0", "", 0, 23)]
    public Animation PhaseOffset { get; } = new(0, 0, 239);

    [Display(GroupName = Group, Name = "Jitter", Description = "セルごとのグリッド開始位置のばらつき（決定的ハッシュ）", Order = 7)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Jitter { get; } = new(0, 0, 100);

    [Display(GroupName = Group, Name = "Seed", Description = "ジッターとシェイクのハッシュの種", Order = 8)]
    [AnimationSlider("F0", "", 0, 999)]
    public Animation Seed { get; } = new(0, 0, 9999);

    [Display(GroupName = Group, Name = "Threshold", Description = "輝度しきい値マスクの敷居。0 でマスク無効", Order = 9)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Threshold { get; } = new(0, 0, 100);

    [Display(GroupName = Group, Name = "Threshold Target", Description = "マスクが通す側（明るい側／暗い側）", Order = 10)]
    [EnumComboBox]
    public StepPrintThresholdTarget ThresholdTarget { get => thresholdTarget; set => Set(ref thresholdTarget, value); }
    StepPrintThresholdTarget thresholdTarget = StepPrintThresholdTarget.Bright;

    [Display(GroupName = Group, Name = "Threshold Softness", Description = "しきい値マスクのぼかし幅", Order = 11)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation ThresholdSoftness { get; } = new(10, 0, 100);

    [Display(GroupName = Group, Name = "Shake Position", Description = "保持コマごとの位置シェイクの振幅（ピクセル）", Order = 12)]
    [AnimationSlider("F1", "px", 0, 100)]
    public Animation ShakePosition { get; } = new(0, 0, 10000);

    [Display(GroupName = Group, Name = "Shake Rotation", Description = "保持コマごとの回転シェイクの振幅（度）", Order = 13)]
    [AnimationSlider("F1", "", 0, 360)]
    public Animation ShakeRotation { get; } = new(0, 0, 360);

    [Display(GroupName = Group, Name = "Shake Zoom", Description = "保持コマごとの拡縮シェイクの振幅", Order = 14)]
    [AnimationSlider("F1", "%", 0, 20)]
    public Animation ShakeZoom { get; } = new(0, 0, 90);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new StepPrintProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() =>
    [
        HoldFrames, ShutterFrames, Decay, PhaseOffset, Jitter, Seed,
        Threshold, ThresholdSoftness, ShakePosition, ShakeRotation, ShakeZoom,
    ];
}
