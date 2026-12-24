using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace AbstractionYmm4;

/// <summary>
/// Track 27 Abstraction（反復バイラテラルで平坦化し、チャンネルごとにずらした
/// ソフト量子化で階調をバンド化し、DoG の暗線を乗算合成するカートゥーン化
/// フィルター。Winnemöller, Olsen &amp; Gooch, SIGGRAPH 2006）を YMM4 で動かす
/// 映像エフェクト。描画は AE 版と同一の Rust 実装（abstraction_ffi.dll）を
/// プロセス内で直接呼ぶ。.aex のホスティングではないため、ワーカープロセスは
/// 使わない。パラメーターの名前・範囲・既定値は AE 版
/// （abstraction_plugin の lib.rs）と一致させる。全パラメーターがスカラーで
/// キーフレーム対応。平坦化と線はフレーム全体から計算される
/// （abstraction_ffi の README 参照）。
/// </summary>
[VideoEffect("Abstraction", ["加工"], ["abstraction", "抽象化", "イラスト化", "バイラテラル", "ONMK"], isAviUtlSupported: false)]
public sealed class AbstractionEffect : VideoEffectBase
{
    const string Group = "Abstraction";

    public override string Label => "Abstraction";

    [Display(GroupName = Group, Name = "Smooth", Description = "バイラテラル平坦化の反復回数（0 で平坦化なし）。AE 版は整数スライダー。こちらはキーフレーム補間で小数になりうるため、ネイティブ側で 0 方向へ切り捨ててから使う", Order = 0)]
    [AnimationSlider("F0", "", 0, 5)]
    public Animation Smooth { get; } = new(3, 0, 10);

    [Display(GroupName = Group, Name = "Quantize", Description = "量子化ステップ数の倍率（チャンネル比 R8:G6:B4 は維持）。大きいほど階調が細かい", Order = 1)]
    [AnimationSlider("F2", "", 0.25, 2)]
    public Animation Quantize { get; } = new(1, 0.25, 8);

    [Display(GroupName = Group, Name = "Edge", Description = "DoG（Difference of Gaussians）の線の強さ。0 で線なし", Order = 2)]
    [AnimationSlider("F2", "", 0, 1.5)]
    public Animation Edge { get; } = new(0.7, 0, 1.5);

    [Display(GroupName = Group, Name = "Mix", Description = "元画像との混合。0% で恒等（元画像そのまま）", Order = 3)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Mix { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new AbstractionProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Smooth, Quantize, Edge, Mix];
}
