using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace RepeatYmm4;

/// <summary>コピーの重なり順。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum RepeatStacking
{
    [Display(Name = "Copies Behind")] CopiesBehind = 1,
    [Display(Name = "Copies In Front")] CopiesInFront = 2,
}

/// <summary>コピーのサンプリング方法。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum RepeatSampling
{
    [Display(Name = "Nearest")] Nearest = 1,
    [Display(Name = "Bilinear")] Bilinear = 2,
}

/// <summary>
/// Track 65 Sa_repeat（レイヤーを Copies 回複製し、コピーごとにオフセット・
/// 回転・スケールをアンカー中心に累積適用、不透明度を Start→End で
/// ランプさせるリピーター）を YMM4 で動かす映像エフェクト。描画は AE 版と
/// 同一の Rust 実装（repeat_ffi.dll）をプロセス内で直接呼ぶ。.aex の
/// ホスティングではないため、ワーカー プロセスは使わない。パラメーターの
/// 名前・範囲・既定値は AE 版（repeat_plugin の lib.rs）と一致させる。
/// AE 版の Anchor はレイヤー画素座標のポイントだが、YMM4 では
/// Track 16 Spectral と同じ慣例で「フレーム寸法に対する割合（%）」の
/// 2 スカラーに分け、プロセッサがフレーム画素座標へ変換して渡す。
/// ポップアップ 2 つは色パラメーターと同じ慣例でキーフレーム対象外の
/// enum プロパティにし、GetAnimatables() には入れない。
/// コピーの配置はフレーム左上を原点とする（repeat_ffi の README 参照）。
/// </summary>
[VideoEffect("Sa_repeat", ["加工"], ["repeat", "リピート", "複製", "ONMK"], isAviUtlSupported: false)]
public sealed class RepeatEffect : VideoEffectBase
{
    const string Group = "Sa_repeat";

    public override string Label => "Sa_repeat";

    [Display(GroupName = Group, Name = "Copies", Description = "原画を含むコピーの総数。累積スケールが潰れたコピーは描画から落ちる", Order = 0)]
    [AnimationSlider("F0", "", 1, 64)]
    public Animation Copies { get; } = new(5, 1, 256);

    [Display(GroupName = Group, Name = "Offset X", Description = "コピーごとの横移動 px。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 1)]
    [AnimationSlider("F1", "px", -500, 500)]
    public Animation OffsetX { get; } = new(60, -30000, 30000);

    [Display(GroupName = Group, Name = "Offset Y", Description = "コピーごとの縦移動 px。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 2)]
    [AnimationSlider("F1", "px", -500, 500)]
    public Animation OffsetY { get; } = new(0, -30000, 30000);

    [Display(GroupName = Group, Name = "Rotation", Description = "コピーごとの回転角（時計回りが正、AE の回転と同じ向き）", Order = 3)]
    [AnimationSlider("F1", "°", -360, 360)]
    public Animation Rotation { get; } = new(0, -3600, 3600);

    [Display(GroupName = Group, Name = "Scale", Description = "コピーごとの拡大縮小（アンカー中心）", Order = 4)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation Scale { get; } = new(100, 0, 1000);

    [Display(GroupName = Group, Name = "Anchor X", Description = "回転・スケールの中心の横位置（アイテムフレーム幅に対する割合）。AE 版はレイヤー画素座標のポイントで、既定はレイヤー中央", Order = 5)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation AnchorX { get; } = new(50, 0, 100);

    [Display(GroupName = Group, Name = "Anchor Y", Description = "回転・スケールの中心の縦位置（アイテムフレーム高さに対する割合）", Order = 6)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation AnchorY { get; } = new(50, 0, 100);

    [Display(GroupName = Group, Name = "Start Opacity", Description = "コピー 0（原画）の不透明度", Order = 7)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation StartOpacity { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "End Opacity", Description = "最後のコピーの不透明度。コピー間で線形にランプする", Order = 8)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation EndOpacity { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Stacking", Description = "Copies Behind = 原画が一番手前、Copies In Front = 最後のコピーが一番手前", Order = 9)]
    [EnumComboBox]
    public RepeatStacking Stacking { get => stacking; set => Set(ref stacking, value); }
    RepeatStacking stacking = RepeatStacking.CopiesBehind;

    [Display(GroupName = Group, Name = "Sampling", Description = "コピーの画素の取り方。Bilinear が原典の既定", Order = 10)]
    [EnumComboBox]
    public RepeatSampling Sampling { get => sampling; set => Set(ref sampling, value); }
    RepeatSampling sampling = RepeatSampling.Bilinear;

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new RepeatProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Copies, OffsetX, OffsetY, Rotation, Scale, AnchorX, AnchorY, StartOpacity, EndOpacity];
}
