using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace InshouYmm4;

/// <summary>
/// Track 08 Sa_inshou（筆触分割：色を混ぜずに短い筆の跡を並べ、見る人の目の中で
/// 色が混ざるようにする）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（sa_inshou_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（sa_inshou_plugin の lib.rs）と
/// 一致させる（名前は AE 版のまま日本語）。スカラー 13 個はキーフレーム対応の
/// Animation、「時間でシードを変える」は [ToggleSlider] の bool
/// （キーフレーム対象外）にする。時間依存はフレーム番号のみで、プロセッサが
/// アイテム内フレームを追加スロットとして渡す。筆の格子はフレーム左上を
/// 原点とする（sa_inshou_ffi の README 参照）。
/// </summary>
[VideoEffect("Sa_inshou", ["加工"], ["inshou", "印象派", "筆", "点描", "divisionism", "ONMK"], isAviUtlSupported: false)]
public sealed class InshouEffect : VideoEffectBase
{
    const string Group = "Sa_inshou";

    public override string Label => "Sa_inshou";

    [Display(GroupName = Group, Name = "筆の大きさ", Description = "筆の幅（原寸の画素）。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 0)]
    [AnimationSlider("F1", "px", 2, 60)]
    public Animation Size { get; } = new(10, 2, 200);

    [Display(GroupName = Group, Name = "筆の長さ", Description = "筆の長さ（幅の何倍か）", Order = 1)]
    [AnimationSlider("F2", "", 1, 6)]
    public Animation Length { get; } = new(2.5, 1, 6);

    [Display(GroupName = Group, Name = "密度", Description = "筆を置くセルの割合。下げると下塗りが見える", Order = 2)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Density { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "細部", Description = "細かい模様のある所に、半分の大きさの筆を重ねる量（0 で重ねない）", Order = 3)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Detail { get; } = new(50, 0, 100);

    [Display(GroupName = Group, Name = "輪郭に沿う", Description = "筆の向きを輪郭（構造テンソル）に合わせる度合い。0 で「角度」のまま", Order = 4)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Follow { get; } = new(80, 0, 100);

    [Display(GroupName = Group, Name = "角度", Description = "輪郭が弱い所での筆の向き（0° が縦、90° が横、時計回り）", Order = 5)]
    [AnimationSlider("F1", "°", 0, 360)]
    public Animation Angle { get; } = new(30, -36000, 36000);

    [Display(GroupName = Group, Name = "角度のばらつき", Description = "筆ごとにランダムに回す幅（±）", Order = 6)]
    [AnimationSlider("F1", "°", 0, 90)]
    public Animation Jitter { get; } = new(15, 0, 90);

    [Display(GroupName = Group, Name = "色の分割", Description = "筆の組を補色の向きに分ける強さ", Order = 7)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Split { get; } = new(35, 0, 100);

    [Display(GroupName = Group, Name = "明るさのばらつき", Description = "筆の組を明るい・暗いに分ける強さ", Order = 8)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Lightness { get; } = new(10, 0, 100);

    [Display(GroupName = Group, Name = "シード", Description = "筆の配置・順番・色の分け方を決める乱数の種。整数へ切り捨てて使う", Order = 9)]
    [AnimationSlider("F0", "", 0, 1000)]
    public Animation Seed { get; } = new(1, -100000, 100000);

    [Display(GroupName = Group, Name = "時間でシードを変える", Description = "オンでフレームごとに筆を置き直す（オフならちらつかない）", Order = 10)]
    [ToggleSlider]
    public bool AnimateSeed { get => animateSeed; set => Set(ref animateSeed, value); }
    bool animateSeed = false;

    [Display(GroupName = Group, Name = "保持フレーム数", Description = "「時間でシードを変える」がオンのとき、何フレームごとに置き直すか。整数へ切り捨てて使う", Order = 11)]
    [AnimationSlider("F0", "", 1, 12)]
    public Animation Hold { get; } = new(1, 1, 1000);

    [Display(GroupName = Group, Name = "ミックス", Description = "元画像との混ぜ具合。0 で無効（恒等）", Order = 12)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Mix { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "色の平坦化", Description = "筆の色を、筆の真下の色ではなく周りの Kuwahara の色にする度合い", Order = 13)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Flatten { get; } = new(80, 0, 100);

    [Display(GroupName = Group, Name = "筆の質感", Description = "毛筋の濃淡、縁のゆらぎ、筆の終わりの細り", Order = 14)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Texture { get; } = new(50, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new InshouProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Size, Length, Density, Detail, Follow, Angle, Jitter, Split, Lightness, Seed, Hold, Mix, Flatten, Texture];
}
