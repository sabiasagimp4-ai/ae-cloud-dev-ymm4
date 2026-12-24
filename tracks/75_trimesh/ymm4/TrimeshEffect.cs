using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace TrimeshYmm4;

/// <summary>重要度の計算と三角形平均に使う色空間。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum TrimeshColorSpace
{
    [Display(Name = "RGB")] Rgb = 1,
    [Display(Name = "OKLab")] Oklab = 2,
}

/// <summary>描画モード。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum TrimeshOutput
{
    [Display(Name = "Flat")] Flat = 1,
    [Display(Name = "Wireframe")] Wireframe = 2,
    [Display(Name = "Flat + Wireframe")] FlatWire = 3,
}

/// <summary>
/// Track 75 Sa_trimesh（画面を三角形メッシュで近似する：何も起きていない
/// ところは大きな三角形、細部は小さな三角形で描くローポリ化）を YMM4 で
/// 動かす映像エフェクト。描画は AE 版と同一の Rust 実装（trimesh_ffi.dll）を
/// プロセス内で直接呼ぶ。.aex のホスティングではないため、ワーカー
/// プロセスは使わない。パラメーターの名前・範囲・既定値は AE 版
/// （trimesh_plugin の lib.rs）と一致させる。ポップアップ 2 つと色
/// （Wire Color）は YMM4 の慣例（Sa_voronize の YMM4 版と同じ）に従い
/// キーフレーム対象外のプロパティにする。メッシュはフレーム全体から組み、
/// 候補点の格子はフレーム左上を原点とする（trimesh_ffi の README 参照）。
/// </summary>
[VideoEffect("Sa_trimesh", ["加工"], ["trimesh", "三角形", "メッシュ", "ドロネー", "ローポリ", "ONMK"], isAviUtlSupported: false)]
public sealed class TrimeshEffect : VideoEffectBase
{
    const string Group = "Sa_trimesh";

    public override string Label => "Sa_trimesh";

    [Display(GroupName = Group, Name = "Triangle Count", Description = "三角形の総数の目安。頂点の選定がこの数に着地する", Order = 0)]
    [AnimationSlider("F0", "", 4, 8000)]
    public Animation TriangleCount { get; } = new(2000, 4, 30000);

    [Display(GroupName = Group, Name = "Detail", Description = "重要度への指数。1 より大きいと賑やかな場所が頂点を奪い、1 より小さいと均一なメッシュに近づく", Order = 1)]
    [AnimationSlider("F2", "", 0, 4)]
    public Animation Detail { get; } = new(1, 0, 10);

    [Display(GroupName = Group, Name = "Edge Importance", Description = "輪郭の強さが頂点密度に効く重み", Order = 2)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation EdgeImportance { get; } = new(100, 0, 1000);

    [Display(GroupName = Group, Name = "Luminance Importance", Description = "輝度の変化が頂点密度に効く重み", Order = 3)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation LuminanceImportance { get; } = new(50, 0, 1000);

    [Display(GroupName = Group, Name = "Color Importance", Description = "色の変化が頂点密度に効く重み", Order = 4)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation ColorImportance { get; } = new(50, 0, 1000);

    [Display(GroupName = Group, Name = "Uniform", Description = "重要度の下駄。平坦な場所にも最低限の頂点を配る", Order = 5)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Uniform { get; } = new(15, 0, 100);

    [Display(GroupName = Group, Name = "Random", Description = "重要度に加えるハッシュノイズの量。頂点配置がばらける", Order = 6)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Random { get; } = new(0, 0, 100);

    [Display(GroupName = Group, Name = "Color Space", Description = "重要度の計算と三角形の平均に使う色空間", Order = 7)]
    [EnumComboBox]
    public TrimeshColorSpace ColorSpace { get => colorSpace; set => Set(ref colorSpace, value); }
    TrimeshColorSpace colorSpace = TrimeshColorSpace.Rgb;

    [Display(GroupName = Group, Name = "Output", Description = "ベタ塗り／ワイヤーフレームだけ／ベタ塗り＋ワイヤーフレーム", Order = 8)]
    [EnumComboBox]
    public TrimeshOutput Output { get => output; set => Set(ref output, value); }
    TrimeshOutput output = TrimeshOutput.Flat;

    [Display(GroupName = Group, Name = "Wire Color", Description = "ワイヤーフレームの線の色", Order = 9)]
    [ColorPicker]
    public Color WireColor { get => wireColor; set => Set(ref wireColor, value); }
    Color wireColor = Colors.Black;

    [Display(GroupName = Group, Name = "Random Seed", Description = "Random のハッシュの種", Order = 10)]
    [AnimationSlider("F0", "", 0, 100)]
    public Animation RandomSeed { get; } = new(0, 0, 9999);

    [Display(GroupName = Group, Name = "Amount", Description = "元画像との合成量。0 で無効（恒等）", Order = 11)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Amount { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new TrimeshProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [TriangleCount, Detail, EdgeImportance, LuminanceImportance, ColorImportance, Uniform, Random, RandomSeed, Amount];
}
