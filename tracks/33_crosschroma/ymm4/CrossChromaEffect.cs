using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace CrossChromaYmm4;

/// <summary>どのチャンネルの輪郭で各チャンネルを動かすか。値は AE 版のポップアップ値（1 始まり）と一致させる。並びは AE 版（effect.rs の Routing::LABELS）と同一で、追加は末尾のみ。</summary>
public enum CrossChromaRouting
{
    [Display(Name = "Forward")] Forward = 1,
    [Display(Name = "Backward")] Backward = 2,
    [Display(Name = "Swap R/G")] SwapRG = 3,
    [Display(Name = "Swap G/B")] SwapGB = 4,
    [Display(Name = "Swap B/R")] SwapBR = 5,
    [Display(Name = "Luminance")] Luminance = 6,
    [Display(Name = "Custom")] Custom = 7,
}

/// <summary>チャンネルの選択。値は AE 版のポップアップ値（1 始まり）と一致させる。並びは AE 版（effect.rs の Channel::LABELS）と同一で、追加は末尾のみ。</summary>
public enum CrossChromaChannel
{
    [Display(Name = "R")] R = 1,
    [Display(Name = "G")] G = 2,
    [Display(Name = "B")] B = 3,
    [Display(Name = "Luminance")] Luminance = 4,
    [Display(Name = "None")] None = 5,
}

/// <summary>変調フィルタの重み付けチャンネルの選び方。値は AE 版のポップアップ値（1 始まり）と一致させる。並びは AE 版（effect.rs の Modulation::LABELS）と同一で、追加は末尾のみ。</summary>
public enum CrossChromaModulation
{
    [Display(Name = "Remaining")] Remaining = 1,
    [Display(Name = "Driver")] Driver = 2,
    [Display(Name = "Self")] Self = 3,
    [Display(Name = "Luminance")] Luminance = 4,
    [Display(Name = "None")] None = 5,
    [Display(Name = "Custom")] Custom = 6,
}

/// <summary>
/// Track 33 CrossChroma（勾配追従クロスチャンネル変位。原典は著者自身の
/// YMM4 エフェクト Sa_crosschroma）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（crosschroma_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（crosschroma_plugin の lib.rs）と一致させる。
/// ポップアップ 7 つとチェックボックス 1 つは YMM4 の慣例（Sa_voronize の
/// YMM4 版と同じ）に従いキーフレーム対象外のプロパティにする。
/// </summary>
[VideoEffect("Sa_crosschroma", ["加工"], ["crosschroma", "色収差", "chromatic aberration", "ONMK"], isAviUtlSupported: false)]
public sealed class CrossChromaEffect : VideoEffectBase
{
    const string Group = "Sa_crosschroma";

    public override string Label => "Sa_crosschroma";

    [Display(GroupName = Group, Name = "Intensity", Description = "変位の総量。各チャンネルが駆動チャンネルの勾配に沿って歩く距離", Order = 0)]
    [AnimationSlider("F1", "px", 0, 100)]
    public Animation Intensity { get; } = new(20, 0, 2000);

    [Display(GroupName = Group, Name = "Angle", Description = "勾配方向の回転。90° で輪郭に沿って色が流れ、0° で輪郭を横切って滲む", Order = 1)]
    [AnimationSlider("F1", "°", -180, 180)]
    public Animation Angle { get; } = new(90, -36000, 36000);

    [Display(GroupName = Group, Name = "Steps", Description = "変位を分割する歩数。多いほど経路が細かく曲がる", Order = 2)]
    [AnimationSlider("F0", "", 1, 32)]
    public Animation Steps { get; } = new(8, 1, 128);

    [Display(GroupName = Group, Name = "Routing", Description = "どのチャンネルの輪郭で各チャンネルを動かすか。Custom では下の Driver で個別に選ぶ", Order = 3)]
    [EnumComboBox]
    public CrossChromaRouting Routing { get => routing; set => Set(ref routing, value); }
    CrossChromaRouting routing = CrossChromaRouting.Forward;

    [Display(GroupName = Group, Name = "Driver R", Description = "Routing = Custom のとき、R を動かす駆動チャンネル", Order = 4)]
    [EnumComboBox]
    public CrossChromaChannel DriverR { get => driverR; set => Set(ref driverR, value); }
    CrossChromaChannel driverR = CrossChromaChannel.G;

    [Display(GroupName = Group, Name = "Driver G", Description = "Routing = Custom のとき、G を動かす駆動チャンネル", Order = 5)]
    [EnumComboBox]
    public CrossChromaChannel DriverG { get => driverG; set => Set(ref driverG, value); }
    CrossChromaChannel driverG = CrossChromaChannel.B;

    [Display(GroupName = Group, Name = "Driver B", Description = "Routing = Custom のとき、B を動かす駆動チャンネル", Order = 6)]
    [EnumComboBox]
    public CrossChromaChannel DriverB { get => driverB; set => Set(ref driverB, value); }
    CrossChromaChannel driverB = CrossChromaChannel.R;

    [Display(GroupName = Group, Name = "Edge Radius", Description = "勾配検出のタップ間隔。1 以下は 4 タップ形、1 より大きいと 8 タップ Sobel", Order = 7)]
    [AnimationSlider("F1", "px", 0, 16)]
    public Animation EdgeRadius { get; } = new(1, 0, 256);

    [Display(GroupName = Group, Name = "Edge Gain", Description = "勾配への感度。大きいほど弱い輪郭でも動き出す", Order = 8)]
    [AnimationSlider("F0", "%", 0, 400)]
    public Animation EdgeGain { get; } = new(100, 0, 10000);

    [Display(GroupName = Group, Name = "Edge Gamma", Description = "勾配応答のガンマ。小さいほど弱い勾配を持ち上げる", Order = 9)]
    [AnimationSlider("F2", "", 0.1, 4)]
    public Animation EdgeGamma { get; } = new(1, 0.05, 10);

    [Display(GroupName = Group, Name = "Modulation", Description = "変調フィルタ（Blur / Morphology）の重み付けに使うチャンネルの選び方。Custom では下の Mod で個別に選ぶ", Order = 10)]
    [EnumComboBox]
    public CrossChromaModulation Modulation { get => modulation; set => Set(ref modulation, value); }
    CrossChromaModulation modulation = CrossChromaModulation.Remaining;

    [Display(GroupName = Group, Name = "Mod R", Description = "Modulation = Custom のとき、R の変調の重みに使うチャンネル", Order = 11)]
    [EnumComboBox]
    public CrossChromaChannel ModR { get => modR; set => Set(ref modR, value); }
    CrossChromaChannel modR = CrossChromaChannel.B;

    [Display(GroupName = Group, Name = "Mod G", Description = "Modulation = Custom のとき、G の変調の重みに使うチャンネル", Order = 12)]
    [EnumComboBox]
    public CrossChromaChannel ModG { get => modG; set => Set(ref modG, value); }
    CrossChromaChannel modG = CrossChromaChannel.R;

    [Display(GroupName = Group, Name = "Mod B", Description = "Modulation = Custom のとき、B の変調の重みに使うチャンネル", Order = 13)]
    [EnumComboBox]
    public CrossChromaChannel ModB { get => modB; set => Set(ref modB, value); }
    CrossChromaChannel modB = CrossChromaChannel.G;

    [Display(GroupName = Group, Name = "Invert Modulation", Description = "変調チャンネルの明るさを反転する", Order = 14)]
    [ToggleSlider]
    public bool InvertModulation { get => invertModulation; set => Set(ref invertModulation, value); }
    bool invertModulation = false;

    [Display(GroupName = Group, Name = "Blur", Description = "移動先の周囲 3×3 の平均へ寄せる量（変調チャンネルの明るさで重み付け）", Order = 15)]
    [AnimationSlider("F0", "%", 0, 100)]
    public Animation Blur { get; } = new(0, 0, 400);

    [Display(GroupName = Group, Name = "Morphology", Description = "正で周囲の最大（膨張）、負で最小（収縮）へ寄せる量（変調チャンネルの明るさで重み付け）", Order = 16)]
    [AnimationSlider("F0", "%", -100, 100)]
    public Animation Morphology { get; } = new(0, -100, 100);

    [Display(GroupName = Group, Name = "Filter Radius", Description = "変調フィルタのタップ間隔。0 では変調フィルタ自体が無効", Order = 17)]
    [AnimationSlider("F1", "px", 0, 16)]
    public Animation FilterRadius { get; } = new(2, 0, 256);

    [Display(GroupName = Group, Name = "Iterations", Description = "エフェクト全体の繰り返し回数。出力が次の入力になる（Mix も毎回効く）", Order = 18)]
    [AnimationSlider("F0", "", 0, 8)]
    public Animation Iterations { get; } = new(1, 0, 16);

    [Display(GroupName = Group, Name = "Mix", Description = "元画像との合成量。0 で無効（恒等）", Order = 19)]
    [AnimationSlider("F0", "%", 0, 100)]
    public Animation Mix { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new CrossChromaProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Intensity, Angle, Steps, EdgeRadius, EdgeGain, EdgeGamma, Blur, Morphology, FilterRadius, Iterations, Mix];
}
