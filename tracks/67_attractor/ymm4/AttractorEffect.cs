using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace AttractorYmm4;

/// <summary>
/// アトラクターの選択肢。値は AE 版ポップアップの 1 始まりの値と一致させ、
/// そのままネイティブへ渡す。
/// </summary>
public enum AttractorKind
{
    [Display(Name = "De Jong")] DeJong = 1,
    [Display(Name = "Clifford")] Clifford = 2,
    [Display(Name = "Svensson")] Svensson = 3,
    [Display(Name = "Fractal Dream")] FractalDream = 4,
}

/// <summary>
/// 歩幅を変調する元の選択肢。値は AE 版ポップアップの 1 始まりの値。
/// </summary>
public enum AttractorModulate
{
    [Display(Name = "None")] None = 1,
    [Display(Name = "Brightness")] Brightness = 2,
    [Display(Name = "Darkness")] Darkness = 3,
    [Display(Name = "Saturation")] Saturation = 4,
    [Display(Name = "Alpha")] Alpha = 5,
}

/// <summary>
/// 出力の選択肢。値は AE 版ポップアップの 1 始まりの値。
/// </summary>
public enum AttractorOutput
{
    [Display(Name = "Warped")] Warped = 1,
    [Display(Name = "Streaks")] Streaks = 2,
    [Display(Name = "Flow Field")] FlowField = 3,
    [Display(Name = "Displacement Map")] DisplacementMap = 4,
}

/// <summary>
/// Track 67 Sa_attractor（ストレンジ・アトラクターを流れ場として読み、
/// 絵をその折り目と盆地に沿って引きずる）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（attractor_ffi.dll）をプロセス内で
/// 直接呼ぶ。.aex のホスティングではないため、ワーカー プロセスは
/// 使わない。パラメーターの名前・範囲・既定値は AE 版
/// （attractor_plugin の lib.rs）と一致させる。ポップアップ 3 つは
/// 色パラメーターと同じ慣例でキーフレーム対象外の enum プロパティにし、
/// GetAnimatables() には入れない。AE 版の Center はレイヤー画素座標の
/// ポイントだが、YMM4 では Track 16 Spectral と同じ慣例で
/// 「フレーム寸法に対する割合（%）」の 2 スカラーに分け、プロセッサが
/// フレーム画素座標へ変換して渡す。
/// </summary>
[VideoEffect("Sa_attractor", ["加工"], ["attractor", "アトラクター", "フロー", "歪み", "ONMK"], isAviUtlSupported: false)]
public sealed class AttractorEffect : VideoEffectBase
{
    const string Group = "Sa_attractor";

    public override string Label => "Sa_attractor";

    [Display(GroupName = Group, Name = "Attractor", Description = "場を与えるストレンジ・アトラクター", Order = 0)]
    [EnumComboBox]
    public AttractorKind Attractor { get => attractor; set => Set(ref attractor, value); }
    AttractorKind attractor = AttractorKind.DeJong;

    [Display(GroupName = Group, Name = "A", Description = "アトラクターの定数 A", Order = 1)]
    [AnimationSlider("F3", "", -4, 4)]
    public Animation A { get; } = new(-2, -10, 10);

    [Display(GroupName = Group, Name = "B", Description = "アトラクターの定数 B", Order = 2)]
    [AnimationSlider("F3", "", -4, 4)]
    public Animation B { get; } = new(-2, -10, 10);

    // 既定値は AE ホストが未操作のスライダへ実際に渡す値に合わせる。
    // AE の float スライダ既定値は f32 の dephault を経由するため、
    // C = -1.2 は -1.2000000476837158 として届く（attractor_ffi の
    // README 参照）。ここでも同じ値を既定にし、未操作時の描画を
    // AE 版とビット単位で一致させる。
    [Display(GroupName = Group, Name = "C", Description = "アトラクターの定数 C", Order = 3)]
    [AnimationSlider("F3", "", -4, 4)]
    public Animation C { get; } = new(-1.2000000476837158, -10, 10);

    [Display(GroupName = Group, Name = "D", Description = "アトラクターの定数 D", Order = 4)]
    [AnimationSlider("F3", "", -4, 4)]
    public Animation D { get; } = new(2, -10, 10);

    [Display(GroupName = Group, Name = "Center X", Description = "場の中心の横位置（アイテムフレーム幅に対する割合）。AE 版はレイヤー画素座標のポイントで、既定はレイヤー中央", Order = 5)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation CenterX { get; } = new(50, 0, 100);

    [Display(GroupName = Group, Name = "Center Y", Description = "場の中心の縦位置（アイテムフレーム高さに対する割合）", Order = 6)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation CenterY { get; } = new(50, 0, 100);

    [Display(GroupName = Group, Name = "Scale", Description = "アトラクター 1 単位あたりの px。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 7)]
    [AnimationSlider("F1", "px", 4, 1000)]
    public Animation Scale { get; } = new(300, 4, 20000);

    [Display(GroupName = Group, Name = "Rotate Flow", Description = "流れの向きの回転", Order = 8)]
    [AnimationSlider("F1", "°", 0, 360)]
    public Animation RotateFlow { get; } = new(0, -36000, 36000);

    [Display(GroupName = Group, Name = "Steps", Description = "流れに沿う積分の歩数。到達距離は Steps × Step Size で決まる。個数なので解像度では拡縮されない", Order = 9)]
    [AnimationSlider("F0", "", 0, 100)]
    public Animation Steps { get; } = new(24, 0, 200);

    [Display(GroupName = Group, Name = "Step Size", Description = "1 歩の長さ px。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 10)]
    [AnimationSlider("F2", "px", 0, 8)]
    public Animation StepSize { get; } = new(2, 0, 16);

    [Display(GroupName = Group, Name = "Modulate By", Description = "歩幅を変調する元。歩行開始点の画素から測る", Order = 11)]
    [EnumComboBox]
    public AttractorModulate ModulateBy { get => modulateBy; set => Set(ref modulateBy, value); }
    AttractorModulate modulateBy = AttractorModulate.None;

    [Display(GroupName = Group, Name = "Modulation", Description = "変調の効き。0 で変調なし（Modulate By が None のときは無効）", Order = 12)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Modulation { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Output", Description = "描くもの。Warped は歩行の終点から、Streaks は歩行に沿って平均して絵を引く。Flow Field / Displacement Map は場そのものを生成する", Order = 13)]
    [EnumComboBox]
    public AttractorOutput Output { get => output; set => Set(ref output, value); }
    AttractorOutput output = AttractorOutput.Warped;

    [Display(GroupName = Group, Name = "Amount", Description = "元画像との合成量。0 で無効（恒等）", Order = 14)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Amount { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new AttractorProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [A, B, C, D, CenterX, CenterY, Scale, RotateFlow, Steps, StepSize, Modulation, Amount];
}
