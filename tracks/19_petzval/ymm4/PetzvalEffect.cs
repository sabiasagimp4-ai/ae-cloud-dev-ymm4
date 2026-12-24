using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace PetzvalYmm4;

/// <summary>
/// Track 19 Petzval（Petzval 型レンズの像面湾曲による周辺デフォーカスと
/// 接線方向ブラーによるスワールを組み合わせる）を YMM4 で動かす映像
/// エフェクト。描画は AE 版と同一の Rust 実装（petzval_ffi.dll）を
/// プロセス内で直接呼ぶ。.aex のホスティングではないため、ワーカー
/// プロセスは使わない。パラメーターの名前・範囲・既定値は AE 版
/// （petzval_plugin の lib.rs）と一致させる。Center X / Y は AE 版自体が
/// フレーム寸法に対する割合（%）の独立したスライダー（有効範囲は
/// フレーム外まで届く）なので、YMM4 版も % のまま保持し、プロセッサは
/// 変換せずネイティブへ渡す。
/// 全パラメーターがスカラーなので全てキーフレーム対応。
/// </summary>
[VideoEffect("Petzval", ["加工"], ["petzval", "ペッツバール", "レンズ", "ボケ", "スワール", "ONMK"], isAviUtlSupported: false)]
public sealed class PetzvalEffect : VideoEffectBase
{
    const string Group = "Petzval";

    public override string Label => "Petzval";

    [Display(GroupName = Group, Name = "Swirl", Description = "周辺の接線方向ブラー（スワール）の強度倍率。0 でスワールなし", Order = 0)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation Swirl { get; } = new(100, 0, 200);

    [Display(GroupName = Group, Name = "Blur", Description = "像面湾曲デフォーカス（6 層のガウス σ）の倍率。0 でデフォーカスなし。Swirl と Blur の両方が 0 のとき入力そのまま", Order = 1)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation Blur { get; } = new(100, 0, 200);

    [Display(GroupName = Group, Name = "Center X", Description = "光学中心の横位置（アイテムフレーム幅に対する割合）。AE 版と同じくフレーム外（−1000〜2000%）にも置ける", Order = 2)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation CenterX { get; } = new(50, -1000, 2000);

    [Display(GroupName = Group, Name = "Center Y", Description = "光学中心の縦位置（アイテムフレーム高さに対する割合）", Order = 3)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation CenterY { get; } = new(50, -1000, 2000);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new PetzvalProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Swirl, Blur, CenterX, CenterY];
}
