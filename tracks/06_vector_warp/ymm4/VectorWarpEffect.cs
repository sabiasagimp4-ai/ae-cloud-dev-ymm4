using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace VectorWarpYmm4;

/// <summary>パスの種類。値は AE 版ポップアップの 1 始まりの値と一致させる。</summary>
public enum VectorWarpPathType
{
    [Display(Name = "Smooth")] Smooth = 1,
    [Display(Name = "Polygon")] Polygon = 2,
}

/// <summary>表示モード。値は AE 版ポップアップの 1 始まりの値と一致させる。</summary>
public enum VectorWarpView
{
    [Display(Name = "Result")] Result = 1,
    [Display(Name = "Paths")] Paths = 2,
    [Display(Name = "Overlay")] Overlay = 3,
}

/// <summary>演算子が開けた隙間の埋め方。値は AE 版ポップアップの 1 始まりの値と一致させる。</summary>
public enum VectorWarpGap
{
    [Display(Name = "Pre-warp Colour")] PreWarpColour = 1,
    [Display(Name = "Transparent")] Transparent = 2,
}

/// <summary>パスの結合モード。値は AE 版ポップアップの 1 始まりの値と一致させる。</summary>
public enum VectorWarpMergeMode
{
    [Display(Name = "Off")] Off = 1,
    [Display(Name = "Add")] Add = 2,
    [Display(Name = "Subtract")] Subtract = 3,
    [Display(Name = "Intersect")] Intersect = 4,
    [Display(Name = "Exclude Intersections")] ExcludeIntersections = 5,
}

/// <summary>トリミングの適用単位。値は AE 版ポップアップの 1 始まりの値と一致させる。</summary>
public enum VectorWarpTrimMode
{
    [Display(Name = "Simultaneously")] Simultaneously = 1,
    [Display(Name = "Individually")] Individually = 2,
}

/// <summary>オフセットの結合部。値は AE 版ポップアップの 1 始まりの値と一致させる。</summary>
public enum VectorWarpJoin
{
    [Display(Name = "Miter")] Miter = 1,
    [Display(Name = "Round")] Round = 2,
    [Display(Name = "Bevel")] Bevel = 3,
}

/// <summary>リピーター複製の重ね順。値は AE 版ポップアップの 1 始まりの値と一致させる。</summary>
public enum VectorWarpComposite
{
    [Display(Name = "Below")] Below = 1,
    [Display(Name = "Above")] Above = 2,
}

/// <summary>ウィグル／ジグザグの点の種類。値は AE 版ポップアップの 1 始まりの値と一致させる。</summary>
public enum VectorWarpPoints
{
    [Display(Name = "Corner")] Corner = 1,
    [Display(Name = "Smooth")] Smooth = 2,
}

/// <summary>サイズ設定の拡縮基準。値は AE 版ポップアップの 1 始まりの値と一致させる。</summary>
public enum VectorWarpSizeScaling
{
    [Display(Name = "Scale to Layer Size")] ScaleToLayerSize = 1,
    [Display(Name = "Fixed Pixels")] FixedPixels = 2,
}

/// <summary>
/// Track 06 Vector Warp（画像をベクターパス化し、パンク・膨張／デシメートと
/// シェイプレイヤーのパス演算子で変形して描き戻す）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（vector_warp_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカープロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（vector_warp_plugin の lib.rs）と
/// 一致させる。ポップアップと色は YMM4 の慣例に従いキーフレーム対象外の
/// プロパティにし、GetAnimatables() には入れない。ピクセル単位の設定は
/// AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率。
/// </summary>
[VideoEffect("Vector Warp", ["加工"], ["vector warp", "ベクター", "ポスタリゼーション", "posterize", "ONMK"], isAviUtlSupported: false)]
public sealed class VectorWarpEffect : VideoEffectBase
{
    const string Group = "Vector Warp";

    public override string Label => "Vector Warp";

    [Display(GroupName = Group, Name = "Posterize Levels", Description = "減色後の色数。各領域は自分の色を持つ", Order = 0)]
    [AnimationSlider("F0", "", 2, 256)]
    public Animation PosterizeLevels { get; } = new(8, 2, 256);

    [Display(GroupName = Group, Name = "Smoothness", Description = "パスの許容誤差 px。大きいほど滑らかでアンカーが減る", Order = 1)]
    [AnimationSlider("F1", "px", 0, 10)]
    public Animation Smoothness { get; } = new(1.5, 0, 100);

    [Display(GroupName = Group, Name = "Min Region", Description = "この一辺の正方形より小さい領域は隣へ統合される（px）", Order = 2)]
    [AnimationSlider("F1", "px", 0, 50)]
    public Animation MinRegion { get; } = new(4, 0, 1000);

    [Display(GroupName = Group, Name = "Pucker & Bloat", Description = "領域ごとの中心まわりの収縮（負）・膨張（正）", Order = 3)]
    [AnimationSlider("F1", "%", -100, 100)]
    public Animation PuckerBloat { get; } = new(0, -100, 100);

    [Display(GroupName = Group, Name = "Decimate", Description = "重要度の低いアンカーを落とす割合", Order = 4)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Decimate { get; } = new(0, 0, 100);

    [Display(GroupName = Group, Name = "Path Type", Description = "Smooth はベジェ曲線、Polygon は直線のパスにする", Order = 5)]
    [EnumComboBox]
    public VectorWarpPathType PathType { get => pathType; set => Set(ref pathType, value); }
    VectorWarpPathType pathType = VectorWarpPathType.Smooth;

    [Display(GroupName = Group, Name = "Outline Width", Description = "輪郭線の太さ px。0 でなし", Order = 6)]
    [AnimationSlider("F1", "px", 0, 20)]
    public Animation OutlineWidth { get; } = new(0, 0, 100);

    [Display(GroupName = Group, Name = "Outline Color", Description = "輪郭線の色", Order = 7)]
    [ColorPicker]
    public Color OutlineColor { get => outlineColor; set => Set(ref outlineColor, value); }
    Color outlineColor = Colors.Black;

    [Display(GroupName = Group, Name = "View", Description = "Result は通常描画、Paths / Overlay はパスとアンカーの確認用", Order = 8)]
    [EnumComboBox]
    public VectorWarpView View { get => view; set => Set(ref view, value); }
    VectorWarpView view = VectorWarpView.Result;

    [Display(GroupName = Group, Name = "Level", Description = "変換の度合い。0 で入力そのまま、100 で設定どおり", Order = 9)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Level { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Gap Fill", Description = "演算子が開けた隙間を変形前の色で埋めるか、透明にするか", Order = 10)]
    [EnumComboBox]
    public VectorWarpGap GapFill { get => gapFill; set => Set(ref gapFill, value); }
    VectorWarpGap gapFill = VectorWarpGap.PreWarpColour;

    [Display(GroupName = Group, Name = "Merge Paths", Description = "同色の領域グループ内でのパスの結合", Order = 11)]
    [EnumComboBox]
    public VectorWarpMergeMode MergePaths { get => mergePaths; set => Set(ref mergePaths, value); }
    VectorWarpMergeMode mergePaths = VectorWarpMergeMode.Off;

    [Display(GroupName = Group, Name = "Trim Start", Description = "パスを切り取る開始位置", Order = 12)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation TrimStart { get; } = new(0, 0, 100);

    [Display(GroupName = Group, Name = "Trim End", Description = "パスを切り取る終了位置", Order = 13)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation TrimEnd { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Trim Offset", Description = "切り取り位置の回転オフセット", Order = 14)]
    [AnimationSlider("F1", "", -360, 360)]
    public Animation TrimOffset { get; } = new(0, -3600, 3600);

    [Display(GroupName = Group, Name = "Trim Multiple Paths", Description = "複数パスへのトリミングの適用単位", Order = 15)]
    [EnumComboBox]
    public VectorWarpTrimMode TrimMultiplePaths { get => trimMultiplePaths; set => Set(ref trimMultiplePaths, value); }
    VectorWarpTrimMode trimMultiplePaths = VectorWarpTrimMode.Simultaneously;

    [Display(GroupName = Group, Name = "Offset Amount", Description = "パスの外側（正）・内側（負）へのオフセット px", Order = 16)]
    [AnimationSlider("F1", "px", -50, 50)]
    public Animation OffsetAmount { get; } = new(0, -100, 100);

    [Display(GroupName = Group, Name = "Offset Line Join", Description = "オフセット時の角の結合部", Order = 17)]
    [EnumComboBox]
    public VectorWarpJoin OffsetLineJoin { get => offsetLineJoin; set => Set(ref offsetLineJoin, value); }
    VectorWarpJoin offsetLineJoin = VectorWarpJoin.Miter;

    [Display(GroupName = Group, Name = "Offset Miter Limit", Description = "Miter 結合の尖りすぎを切り替える限界", Order = 18)]
    [AnimationSlider("F1", "", 1, 10)]
    public Animation OffsetMiterLimit { get; } = new(4, 1, 20);

    [Display(GroupName = Group, Name = "Repeater Copies", Description = "複製の数（1 で複製なし）", Order = 19)]
    [AnimationSlider("F0", "", 1, 50)]
    public Animation RepeaterCopies { get; } = new(1, 1, 50);

    [Display(GroupName = Group, Name = "Repeater Offset", Description = "複製の開始番号のずらし", Order = 20)]
    [AnimationSlider("F0", "", -50, 50)]
    public Animation RepeaterOffset { get; } = new(0, -50, 50);

    [Display(GroupName = Group, Name = "Repeater Center X", Description = "複製の中心の横位置（フレーム寸法に対する割合）", Order = 21)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation RepeaterCenterX { get; } = new(50, -1000, 2000);

    [Display(GroupName = Group, Name = "Repeater Center Y", Description = "複製の中心の縦位置（フレーム寸法に対する割合）", Order = 22)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation RepeaterCenterY { get; } = new(50, -1000, 2000);

    [Display(GroupName = Group, Name = "Repeater Position X", Description = "複製ごとの横方向のずらし px", Order = 23)]
    [AnimationSlider("F1", "px", -200, 200)]
    public Animation RepeaterPositionX { get; } = new(0, -4000, 4000);

    [Display(GroupName = Group, Name = "Repeater Position Y", Description = "複製ごとの縦方向のずらし px", Order = 24)]
    [AnimationSlider("F1", "px", -200, 200)]
    public Animation RepeaterPositionY { get; } = new(0, -4000, 4000);

    [Display(GroupName = Group, Name = "Repeater Scale", Description = "複製ごとの拡縮率", Order = 25)]
    [AnimationSlider("F1", "%", 50, 200)]
    public Animation RepeaterScale { get; } = new(100, 1, 1000);

    [Display(GroupName = Group, Name = "Repeater Rotation", Description = "複製ごとの回転", Order = 26)]
    [AnimationSlider("F1", "", -360, 360)]
    public Animation RepeaterRotation { get; } = new(0, -3600, 3600);

    [Display(GroupName = Group, Name = "Repeater Start Opacity", Description = "最初の複製の不透明度", Order = 27)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation RepeaterStartOpacity { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Repeater End Opacity", Description = "最後の複製の不透明度", Order = 28)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation RepeaterEndOpacity { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Repeater Composite", Description = "複製を元画像の下に重ねるか上に重ねるか", Order = 29)]
    [EnumComboBox]
    public VectorWarpComposite RepeaterComposite { get => repeaterComposite; set => Set(ref repeaterComposite, value); }
    VectorWarpComposite repeaterComposite = VectorWarpComposite.Above;

    [Display(GroupName = Group, Name = "Round Corners Radius", Description = "角を丸める半径 px。0 で無効", Order = 30)]
    [AnimationSlider("F1", "px", 0, 100)]
    public Animation RoundCornersRadius { get; } = new(0, 0, 500);

    [Display(GroupName = Group, Name = "Twist Angle", Description = "中心まわりの旋回角", Order = 31)]
    [AnimationSlider("F1", "", -360, 360)]
    public Animation TwistAngle { get; } = new(0, -3600, 3600);

    [Display(GroupName = Group, Name = "Twist Center X", Description = "旋回中心の横位置（フレーム寸法に対する割合）", Order = 32)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation TwistCenterX { get; } = new(50, -1000, 2000);

    [Display(GroupName = Group, Name = "Twist Center Y", Description = "旋回中心の縦位置（フレーム寸法に対する割合）", Order = 33)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation TwistCenterY { get; } = new(50, -1000, 2000);

    [Display(GroupName = Group, Name = "Wiggle Size", Description = "ウィグルの振幅 px。0 で無効", Order = 34)]
    [AnimationSlider("F1", "px", 0, 50)]
    public Animation WiggleSize { get; } = new(0, 0, 500);

    [Display(GroupName = Group, Name = "Wiggle Detail", Description = "ウィグルの細かさ（オクターブ数）", Order = 35)]
    [AnimationSlider("F0", "", 0, 20)]
    public Animation WiggleDetail { get; } = new(2, 0, 20);

    [Display(GroupName = Group, Name = "Wiggle Points", Description = "ウィグルで挿入する点の種類", Order = 36)]
    [EnumComboBox]
    public VectorWarpPoints WigglePoints { get => wigglePoints; set => Set(ref wigglePoints, value); }
    VectorWarpPoints wigglePoints = VectorWarpPoints.Smooth;

    [Display(GroupName = Group, Name = "Wiggle Correlation", Description = "隣り合う点のウィグルの相関", Order = 37)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation WiggleCorrelation { get; } = new(50, 0, 100);

    [Display(GroupName = Group, Name = "Wiggle Temporal Phase", Description = "ウィグルの時間方向の位相", Order = 38)]
    [AnimationSlider("F1", "", -360, 360)]
    public Animation WiggleTemporalPhase { get; } = new(0, -100000, 100000);

    [Display(GroupName = Group, Name = "Wiggle Spatial Phase", Description = "ウィグルの空間方向の位相", Order = 39)]
    [AnimationSlider("F1", "", -360, 360)]
    public Animation WiggleSpatialPhase { get; } = new(0, -100000, 100000);

    [Display(GroupName = Group, Name = "Wiggle Seed", Description = "ウィグルの乱数シード", Order = 40)]
    [AnimationSlider("F0", "", 0, 10000)]
    public Animation WiggleSeed { get; } = new(0, 0, 10000);

    [Display(GroupName = Group, Name = "Zig Zag Size", Description = "ジグザグの振幅 px。0 で無効", Order = 41)]
    [AnimationSlider("F1", "px", 0, 50)]
    public Animation ZigZagSize { get; } = new(0, 0, 500);

    [Display(GroupName = Group, Name = "Zig Zag Ridges", Description = "ジグザグの山の数", Order = 42)]
    [AnimationSlider("F0", "", 1, 50)]
    public Animation ZigZagRidges { get; } = new(4, 1, 50);

    [Display(GroupName = Group, Name = "Zig Zag Points", Description = "ジグザグで挿入する点の種類", Order = 43)]
    [EnumComboBox]
    public VectorWarpPoints ZigZagPoints { get => zigZagPoints; set => Set(ref zigZagPoints, value); }
    VectorWarpPoints zigZagPoints = VectorWarpPoints.Corner;

    [Display(GroupName = Group, Name = "Min Width", Description = "この太さより細い領域は隣へ統合される（px）。線として残す場合は Keep Lines 併用", Order = 44)]
    [AnimationSlider("F1", "px", 0, 10)]
    public Animation MinWidth { get; } = new(3, 0, 20);

    [Display(GroupName = Group, Name = "Denoise", Description = "減色前にかけるエッジ保存平滑化の半径 px。0 でなし", Order = 45)]
    [AnimationSlider("F1", "px", 0, 8)]
    public Animation Denoise { get; } = new(4, 0, 8);

    [Display(GroupName = Group, Name = "Keep Lines", Description = "細い線を領域統合から外してストロークとして残す強さ", Order = 46)]
    [AnimationSlider("F1", "%", 0, 50)]
    public Animation KeepLines { get; } = new(15, 0, 100);

    [Display(GroupName = Group, Name = "Edge Smoothing", Description = "色境界をなめらかにする投票のシグマ px。0 でなし", Order = 47)]
    [AnimationSlider("F1", "px", 0, 3)]
    public Animation EdgeSmoothing { get; } = new(1.5, 0, 3);

    [Display(GroupName = Group, Name = "Gradient Fill", Description = "領域内に線形グラデーションを fitted する強さ。0 でベタ塗り", Order = 48)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation GradientFill { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Edge Snap", Description = "輪郭を近くの最強エッジへ吸着させる距離 px。0 でなし", Order = 49)]
    [AnimationSlider("F1", "px", 0, 3)]
    public Animation EdgeSnap { get; } = new(0, 0, 3);

    [Display(GroupName = Group, Name = "Size Scaling", Description = "サイズ系設定をレイヤー寸法に合わせて拡縮するか、固定ピクセルにするか", Order = 50)]
    [EnumComboBox]
    public VectorWarpSizeScaling SizeScaling { get => sizeScaling; set => Set(ref sizeScaling, value); }
    VectorWarpSizeScaling sizeScaling = VectorWarpSizeScaling.ScaleToLayerSize;

    [Display(GroupName = Group, Name = "Turbulence", Description = "乱流変形の平均移動量 px。0 で無効", Order = 51)]
    [AnimationSlider("F1", "px", 0, 300)]
    public Animation Turbulence { get; } = new(0, 0, 2000);

    [Display(GroupName = Group, Name = "Turbulence Size", Description = "乱流の最大の渦の大きさ px", Order = 52)]
    [AnimationSlider("F1", "px", 20, 1000)]
    public Animation TurbulenceSize { get; } = new(250, 1, 4000);

    [Display(GroupName = Group, Name = "Turbulence Complexity", Description = "乱流のオクターブ数", Order = 53)]
    [AnimationSlider("F0", "", 1, 6)]
    public Animation TurbulenceComplexity { get; } = new(3, 1, 6);

    [Display(GroupName = Group, Name = "Turbulence Evolution", Description = "乱流の位相", Order = 54)]
    [AnimationSlider("F1", "", -360, 360)]
    public Animation TurbulenceEvolution { get; } = new(0, -100000, 100000);

    [Display(GroupName = Group, Name = "Polar Warp", Description = "領域ごとの極座標ワープのブレンド。0 で無効", Order = 55)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation PolarWarp { get; } = new(0, 0, 100);

    [Display(GroupName = Group, Name = "Polar Angle", Description = "極座標ワープで長辺が覆う角度", Order = 56)]
    [AnimationSlider("F1", "", 0, 720)]
    public Animation PolarAngle { get; } = new(360, 0, 1440);

    [Display(GroupName = Group, Name = "Polar Share", Description = "極座標ワープを適用する領域の割合", Order = 57)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation PolarShare { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Polar Seed", Description = "極座標ワープの乱数シード", Order = 58)]
    [AnimationSlider("F0", "", 0, 10000)]
    public Animation PolarSeed { get; } = new(0, 0, 10000);

    [Display(GroupName = Group, Name = "Polar Center Spread", Description = "極（中心）を領域中心からずらせる距離（領域の長辺に対する割合）", Order = 59)]
    [AnimationSlider("F1", "%", 0, 400)]
    public Animation PolarCenterSpread { get; } = new(0, 0, 1000);

    [Display(GroupName = Group, Name = "Centroid Scale", Description = "各領域をその重心まわりに一様拡縮する。100 で不変", Order = 60)]
    [AnimationSlider("F1", "%", 50, 200)]
    public Animation CentroidScale { get; } = new(100, 0, 300);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new VectorWarpProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [
        PosterizeLevels, Smoothness, MinRegion, PuckerBloat, Decimate,
        OutlineWidth, Level,
        TrimStart, TrimEnd, TrimOffset,
        OffsetAmount, OffsetMiterLimit,
        RepeaterCopies, RepeaterOffset, RepeaterCenterX, RepeaterCenterY,
        RepeaterPositionX, RepeaterPositionY, RepeaterScale, RepeaterRotation,
        RepeaterStartOpacity, RepeaterEndOpacity,
        RoundCornersRadius,
        TwistAngle, TwistCenterX, TwistCenterY,
        WiggleSize, WiggleDetail, WiggleCorrelation,
        WiggleTemporalPhase, WiggleSpatialPhase, WiggleSeed,
        ZigZagSize, ZigZagRidges,
        MinWidth, Denoise, KeepLines, EdgeSmoothing, GradientFill, EdgeSnap,
        Turbulence, TurbulenceSize, TurbulenceComplexity, TurbulenceEvolution,
        PolarWarp, PolarAngle, PolarShare, PolarSeed, PolarCenterSpread,
        CentroidScale,
    ];
}
