using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace DisplaceEdgeYmm4;

/// <summary>出力モード。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum DisplaceEdgeOutputMode
{
    [Display(Name = "Composite")] Composite = 1,
    [Display(Name = "Flow Direction")] FlowDirection = 2,
    [Display(Name = "Strength Mask")] StrengthMask = 3,
}

/// <summary>分光スイープのサンプリング品質。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum DisplaceEdgeSamplingQuality
{
    [Display(Name = "Standard")] Standard = 1,
    [Display(Name = "Fast")] Fast = 2,
}

/// <summary>
/// Track 34 DisplaceEdge（輪郭を液体ガラスのように屈折させる。原典は作者自身の
/// YMM4 エフェクト Sa_displacedge）を YMM4 で動かす映像エフェクト。描画は
/// AE 版と同一の Rust 実装（displaceedge_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（displaceedge_plugin の lib.rs）と
/// 一致させる。ポップアップ 2 つは YMM4 の慣例（Sa_voronize の YMM4 版と同じ）
/// に従いキーフレーム対象外のプロパティにする。整数スライダー
/// （Threshold / Turbulence Detail / Dispersion Steps / Seed / Phase）は
/// AE 版では整数で、端数を持つ値はネイティブ側の境界変換で 0 方向へ
/// 切り捨てられる。時間依存はフレーム番号のみ
/// （animTime = Frame × Flow Speed + Phase）で、フレーム番号はプロセッサが
/// 追加スロットとして渡す。
/// エッジ場はフレーム全体で決まるため、AE ではレイヤー全体が母集団だが、
/// こちらではアイテムのフレームが母集団になる（displaceedge_ffi の README 参照）。
/// </summary>
[VideoEffect("Sa_displacedge", ["加工"], ["displacedge", "屈折", "輪郭", "液体ガラス", "refraction", "ONMK"], isAviUtlSupported: false)]
public sealed class DisplaceEdgeEffect : VideoEffectBase
{
    const string Group = "Sa_displacedge";

    public override string Label => "Sa_displacedge";

    [Display(GroupName = Group, Name = "Detection Scale", Description = "エッジ検出（Scharr）のタップ間隔。大きいほど太い輪郭に反応する", Order = 0)]
    [AnimationSlider("F1", "px", 0, 32)]
    public Animation DetectionScale { get; } = new(1.5, 0, 32);

    [Display(GroupName = Group, Name = "Threshold", Description = "輪郭として拾う勾配の敷居（0〜255 単位、内部では ×0.12/255 がカットオフ）", Order = 1)]
    [AnimationSlider("F0", "", 0, 255)]
    public Animation Threshold { get; } = new(40, 0, 255);

    [Display(GroupName = Group, Name = "Contrast", Description = "マスクのガンマ（mask^(1/Contrast)）。大きいほど弱い輪郭も拾う", Order = 2)]
    [AnimationSlider("F2", "", 0.01, 16)]
    public Animation Contrast { get; } = new(1, 0.01, 16);

    [Display(GroupName = Group, Name = "Radius", Description = "エッジ場をぼかす広がり（σ、描画画素単位）。既定値 48 はフルサイズ向け", Order = 3)]
    [AnimationSlider("F1", "px", 0, 512)]
    public Animation Radius { get; } = new(48, 0, 512);

    [Display(GroupName = Group, Name = "Strength", Description = "変位の最大量（描画画素単位）", Order = 4)]
    [AnimationSlider("F1", "px", 0, 400)]
    public Animation Strength { get; } = new(46, 0, 2000);

    [Display(GroupName = Group, Name = "Turbulence", Description = "流れのブレンド。0 でエッジ法線方向のみ、100 でカールノイズの渦のみ", Order = 5)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Turbulence { get; } = new(60, 0, 100);

    [Display(GroupName = Group, Name = "Turbulence Detail", Description = "カールノイズの fBm オクターブ数", Order = 6)]
    [AnimationSlider("F0", "", 1, 8)]
    public Animation TurbulenceDetail { get; } = new(4, 1, 8);

    [Display(GroupName = Group, Name = "Swirl Size", Description = "渦の大きさ（ノイズ 1 単位あたりの画素数）。大きいほど大きな渦", Order = 7)]
    [AnimationSlider("F0", "px", 8, 4000)]
    public Animation SwirlSize { get; } = new(220, 8, 4000);

    [Display(GroupName = Group, Name = "Flow Speed", Description = "アニメーション速度の倍率。0 でフレームが進んでも変化しない", Order = 8)]
    [AnimationSlider("F1", "%", 0, 1000)]
    public Animation FlowSpeed { get; } = new(100, 0, 10000);

    [Display(GroupName = Group, Name = "Dispersion", Description = "分光スイープの量。0 ではスイープ自体が無効になる", Order = 9)]
    [AnimationSlider("F1", "%", 0, 800)]
    public Animation Dispersion { get; } = new(35, 0, 3200);

    [Display(GroupName = Group, Name = "Dispersion Steps", Description = "分光スイープのタップ数", Order = 10)]
    [AnimationSlider("F0", "", 3, 128)]
    public Animation DispersionSteps { get; } = new(16, 3, 128);

    [Display(GroupName = Group, Name = "Warp Red", Description = "赤端のワープ比（分光方向のずれ量への倍率）", Order = 11)]
    [AnimationSlider("F1", "%", -800, 800)]
    public Animation WarpRed { get; } = new(50, -800, 800);

    [Display(GroupName = Group, Name = "Warp Blue", Description = "青端のワープ比（分光方向のずれ量への倍率）", Order = 12)]
    [AnimationSlider("F1", "%", -800, 800)]
    public Animation WarpBlue { get; } = new(100, -800, 800);

    [Display(GroupName = Group, Name = "Warp Rotation", Description = "分光方向をエッジ勾配に対して回す角度", Order = 13)]
    [AnimationSlider("F1", "", -180, 180)]
    public Animation WarpRotation { get; } = new(0, -180, 180);

    [Display(GroupName = Group, Name = "Iridescence", Description = "稜線に乗る虹色グリントの強さ。0 かつ Dispersion 0（または Strength 0）で無効（恒等）", Order = 14)]
    [AnimationSlider("F0", "%", 0, 100)]
    public Animation Iridescence { get; } = new(55, 0, 100);

    [Display(GroupName = Group, Name = "Light Angle", Description = "グリントが利く方向（角度）", Order = 15)]
    [AnimationSlider("F1", "", -180, 180)]
    public Animation LightAngle { get; } = new(55, -180, 180);

    [Display(GroupName = Group, Name = "Seed", Description = "渦パターンのシード（空間オフセット）", Order = 16)]
    [AnimationSlider("F0", "", -4096, 4096)]
    public Animation Seed { get; } = new(0, -4096, 4096);

    [Display(GroupName = Group, Name = "Phase", Description = "アニメーション開始位置のオフセット（フレーム等価単位）", Order = 17)]
    [AnimationSlider("F0", "", -10000, 10000)]
    public Animation Phase { get; } = new(0, -10000, 10000);

    [Display(GroupName = Group, Name = "Output", Description = "合成結果／流れ方向のデバッグ表示／強さマスクのデバッグ表示", Order = 18)]
    [EnumComboBox]
    public DisplaceEdgeOutputMode Output { get => output; set => Set(ref output, value); }
    DisplaceEdgeOutputMode output = DisplaceEdgeOutputMode.Composite;

    [Display(GroupName = Group, Name = "Sampling Quality", Description = "分光スイープの品質。Fast は質量と一次モーメントを保ったまま最大 8 タップへ凝縮する", Order = 19)]
    [EnumComboBox]
    public DisplaceEdgeSamplingQuality SamplingQuality { get => samplingQuality; set => Set(ref samplingQuality, value); }
    DisplaceEdgeSamplingQuality samplingQuality = DisplaceEdgeSamplingQuality.Standard;

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new DisplaceEdgeProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [DetectionScale, Threshold, Contrast, Radius, Strength, Turbulence, TurbulenceDetail, SwirlSize, FlowSpeed, Dispersion, DispersionSteps, WarpRed, WarpBlue, WarpRotation, Iridescence, LightAngle, Seed, Phase];
}
