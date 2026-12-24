using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace CoolBlurYmm4;

/// <summary>合焦モード。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum CoolBlurFocusMode
{
    [Display(Name = "Linear")] Linear = 1,
    [Display(Name = "Radial")] Radial = 2,
    [Display(Name = "Depth Map")] DepthMap = 3,
    [Display(Name = "Uniform")] Uniform = 4,
}

/// <summary>品質段。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum CoolBlurQuality
{
    [Display(Name = "Fast")] Fast = 1,
    [Display(Name = "Balanced")] Balanced = 2,
    [Display(Name = "High")] High = 3,
}

/// <summary>
/// Track 36 CoolBlur（スペクトル分散レンズブラー：R, G, B を異なる半径で
/// ぼかし、合焦面から外れた領域が実レンズのように色縁取りする）を YMM4 で
/// 動かす映像エフェクト。描画は AE 版と同一の Rust 実装（coolblur_ffi.dll）を
/// プロセス内で直接呼ぶ。.aex のホスティングではないため、ワーカー
/// プロセスは使わない。パラメーターの名前・範囲・既定値は AE 版
/// （coolblur_plugin の lib.rs）と一致させる。
/// AE 版の Focus Center はレイヤー画素座標のポイントだが、YMM4 では
/// Track 42 Swirl と同じ慣例で「フレーム寸法に対する割合（%）」の
/// 2 スカラーに分け、プロセッサがフレーム画素座標へ変換して渡す。
/// ポップアップ 2 つ・チェックボックス 4 つ・色 3 つは YMM4 の慣例
/// （Sa_voronize の YMM4 版と同じ）に従いキーフレーム対象外のプロパティにする。
/// AE 版の Depth Layer（レイヤーパラメーター）は第 2 の画像を渡す手段が
/// ないため持たない：Focus Mode = Depth Map は AE 版で Depth Layer
/// 未設定のときと同じ描画（深度なし＝全面シャープ）になる
/// （coolblur_ffi の README 参照）。
/// フォーカスマップとぼかしはフレーム全体で決まるため、AE ではレイヤー
/// 全体が母集団だが、こちらではアイテムのフレームが母集団になる。
/// </summary>
[VideoEffect("CoolBlur", ["加工"], ["coolblur", "レンズブラー", "lens blur", "分散", "dispersion", "ボケ", "ONMK"], isAviUtlSupported: false)]
public sealed class CoolBlurEffect : VideoEffectBase
{
    const string Group = "CoolBlur";

    public override string Label => "CoolBlur";

    [Display(GroupName = Group, Name = "Focus Mode", Description = "合焦面の形。Depth Map は Depth Layer を持たないため全面シャープになる（AE 版で未設定時と同じ）", Order = 0)]
    [EnumComboBox]
    public CoolBlurFocusMode FocusMode { get => focusMode; set => Set(ref focusMode, value); }
    CoolBlurFocusMode focusMode = CoolBlurFocusMode.Linear;

    [Display(GroupName = Group, Name = "Focus Center X", Description = "合焦中心の横位置（アイテムフレーム幅に対する割合）。AE 版はレイヤー画素座標のポイントで、既定はレイヤー中央", Order = 1)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation FocusCenterX { get; } = new(50, 0, 100);

    [Display(GroupName = Group, Name = "Focus Center Y", Description = "合焦中心の縦位置（アイテムフレーム高さに対する割合）", Order = 2)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation FocusCenterY { get; } = new(50, 0, 100);

    [Display(GroupName = Group, Name = "Focus Width", Description = "Linear では合焦帯の幅、Radial ではシャープな円盤の半径（描画画素単位）。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 3)]
    [AnimationSlider("F1", "px", 0, 4000)]
    public Animation FocusWidth { get; } = new(200, 0, 4000);

    [Display(GroupName = Group, Name = "Feather", Description = "合焦帯からぼけへの落ちの柔らかさ（描画画素単位）。ダウンスケール倍率は Focus Width と同じ扱い", Order = 4)]
    [AnimationSlider("F1", "px", 0, 2000)]
    public Animation Feather { get; } = new(300, 0, 2000);

    [Display(GroupName = Group, Name = "Angle", Description = "Linear の合焦帯の角度", Order = 5)]
    [AnimationSlider("F1", "°", -180, 180)]
    public Animation Angle { get; } = new(0, -36000, 36000);

    [Display(GroupName = Group, Name = "Invert", Description = "合焦とぼけを反転する", Order = 6)]
    [ToggleSlider]
    public bool Invert { get => invert; set => Set(ref invert, value); }
    bool invert = false;

    [Display(GroupName = Group, Name = "Focus Distance", Description = "Depth Map モードで合焦する深度（0〜1）。Depth Layer を持たないため現在は使われない", Order = 7)]
    [AnimationSlider("F3", "", 0, 1)]
    public Animation FocusDistance { get; } = new(0.5, 0, 1);

    [Display(GroupName = Group, Name = "Focus Range", Description = "Depth Map モードの合焦の広さ（0〜1）。同上", Order = 8)]
    [AnimationSlider("F3", "", 0, 1)]
    public Animation FocusRange { get; } = new(0.1, 0, 1);

    [Display(GroupName = Group, Name = "Depth Feather", Description = "Depth Map モードの深度方向の落ちの柔らかさ（0〜1）。同上", Order = 9)]
    [AnimationSlider("F3", "", 0, 1)]
    public Animation DepthFeather { get; } = new(0.2, 0, 1);

    [Display(GroupName = Group, Name = "Max Radius", Description = "最大ぼけ半径（描画画素単位）。ダウンスケール倍率は Focus Width と同じ扱い", Order = 10)]
    [AnimationSlider("F1", "px", 0, 100)]
    public Animation MaxRadius { get; } = new(20, 0, 400);

    [Display(GroupName = Group, Name = "Bokeh Edge", Description = "ボケ円盤のエッジ形状。−100 でソフト、+100 でリング状", Order = 11)]
    [AnimationSlider("F1", "%", -100, 100)]
    public Animation BokehEdge { get; } = new(0, -100, 100);

    [Display(GroupName = Group, Name = "Highlight Boost", Description = "ぼかす前にハイライトを持ち上げるピボット冪ブーストの量", Order = 12)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation HighlightBoost { get; } = new(30, 0, 100);

    [Display(GroupName = Group, Name = "Highlight Threshold", Description = "ブーストのピボット輝度", Order = 13)]
    [AnimationSlider("F2", "", 0.05, 1)]
    public Animation HighlightThreshold { get; } = new(0.8, 0.05, 1);

    [Display(GroupName = Group, Name = "Bokeh Emphasis", Description = "玉ボケ強調（YMM4 版 Sa_coolblur 由来）：ハイライトを分離して中間半径でぼかし、スクリーン合成する。0 で無効", Order = 14)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation BokehEmphasis { get; } = new(0, 0, 200);

    [Display(GroupName = Group, Name = "Dispersion", Description = "スペクトル分散の量。内部では ×0.003（333 で内側タップが完全シャープ）。負で反転", Order = 15)]
    [AnimationSlider("F1", "", -200, 200)]
    public Animation Dispersion { get; } = new(25, -1000, 1000);

    [Display(GroupName = Group, Name = "Anamorphic Ratio", Description = "ボケの縦横比。1 で円形、大きいほど横長", Order = 16)]
    [AnimationSlider("F2", "", 0.5, 2)]
    public Animation AnamorphicRatio { get; } = new(1, 0.5, 2);

    [Display(GroupName = Group, Name = "Show Focus Map", Description = "ぼけ量マップをグレースケールで表示する（デバッグ用）", Order = 17)]
    [ToggleSlider]
    public bool ShowFocusMap { get => showFocusMap; set => Set(ref showFocusMap, value); }
    bool showFocusMap = false;

    [Display(GroupName = Group, Name = "Quality", Description = "FFT の半径ビン比と玉ボケ強調のタップ数", Order = 18)]
    [EnumComboBox]
    public CoolBlurQuality Quality { get => quality; set => Set(ref quality, value); }
    CoolBlurQuality quality = CoolBlurQuality.Balanced;

    [Display(GroupName = Group, Name = "Disperse Color 1 (Inner)", Description = "内側タップの色（分散カラー）", Order = 19)]
    [ColorPicker]
    public Color DisperseColor1 { get => disperseColor1; set => Set(ref disperseColor1, value); }
    Color disperseColor1 = Colors.Red;

    [Display(GroupName = Group, Name = "Disperse Color 2 (Mid)", Description = "中間タップの色（分散カラー）", Order = 20)]
    [ColorPicker]
    public Color DisperseColor2 { get => disperseColor2; set => Set(ref disperseColor2, value); }
    Color disperseColor2 = Colors.Green;

    [Display(GroupName = Group, Name = "Disperse Color 3 (Outer)", Description = "外側タップの色（分散カラー）", Order = 21)]
    [ColorPicker]
    public Color DisperseColor3 { get => disperseColor3; set => Set(ref disperseColor3, value); }
    Color disperseColor3 = Colors.Blue;

    [Display(GroupName = Group, Name = "Edge Repeat", Description = "FFT のパディングを端の複製にする。オフではゼロ埋め", Order = 22)]
    [ToggleSlider]
    public bool EdgeRepeat { get => edgeRepeat; set => Set(ref edgeRepeat, value); }
    bool edgeRepeat = true;

    [Display(GroupName = Group, Name = "Linear Light", Description = "リニア光でぼかす。オフでは sRGB 空間のまま処理する", Order = 23)]
    [ToggleSlider]
    public bool LinearLight { get => linearLight; set => Set(ref linearLight, value); }
    bool linearLight = true;

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new CoolBlurProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() =>
    [
        FocusCenterX, FocusCenterY, FocusWidth, Feather, Angle,
        FocusDistance, FocusRange, DepthFeather, MaxRadius,
        BokehEdge, HighlightBoost, HighlightThreshold, BokehEmphasis,
        Dispersion, AnamorphicRatio,
    ];
}
