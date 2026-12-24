using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace SvdrankYmm4;

/// <summary>ランクの決め方。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum SvdrankRankMode
{
    [Display(Name = "Count")] Count = 1,
    [Display(Name = "Energy %")] Energy = 2,
}

/// <summary>分解する行列の組み方。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum SvdrankChannels
{
    [Display(Name = "RGB Separate")] Separate = 1,
    [Display(Name = "Luma Only")] Luma = 2,
    [Display(Name = "RGB Side by Side")] SideBySide = 3,
}

/// <summary>表示モード。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum SvdrankView
{
    [Display(Name = "Result")] Result = 1,
    [Display(Name = "Residual (Original - Result)")] Residual = 2,
    [Display(Name = "Component k Only")] Component = 3,
    [Display(Name = "Singular Values")] Spectrum = 4,
}

/// <summary>アルファの扱い。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum SvdrankAlphaMode
{
    [Display(Name = "Keep")] Keep = 1,
    [Display(Name = "Decompose")] Decompose = 2,
}

/// <summary>
/// Track 07 Sa_svdrank（画像を行列とみなして特異値分解し、上位の特異値だけで
/// 描き戻す低ランク近似）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（sa_svdrank_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（sa_svdrank_plugin の lib.rs）と一致させる。
/// ポップアップ 4 つとチェックボックス 1 つは YMM4 の慣例（Sa_voronize の YMM4 版と
/// 同じ）に従いキーフレーム対象外のプロパティにする。
/// SVD はアイテムのフレーム全体から計算する（AE 版がレイヤー全体を
/// チェックアウトするのと同じで、部分描画の継ぎ目は生じない）。
/// </summary>
[VideoEffect("Sa_svdrank", ["加工"], ["svdrank", "SVD", "特異値分解", "低ランク", "PCA", "ONMK"], isAviUtlSupported: false)]
public sealed class SvdrankEffect : VideoEffectBase
{
    const string Group = "Sa_svdrank";

    public override string Label => "Sa_svdrank";

    [Display(GroupName = Group, Name = "Rank Mode", Description = "特異値の数で指定するか、エネルギー（σ² の和）の割合で指定するか", Order = 0)]
    [EnumComboBox]
    public SvdrankRankMode RankMode { get => rankMode; set => Set(ref rankMode, value); }
    SvdrankRankMode rankMode = SvdrankRankMode.Count;

    [Display(GroupName = Group, Name = "Rank", Description = "使う特異値の数。小さいほど縦横の縞だけの絵になる。View = Component k Only のときは何番目の成分を見るか", Order = 1)]
    [AnimationSlider("F0", "", 1, 200)]
    public Animation Rank { get; } = new(20, 1, 4096);

    [Display(GroupName = Group, Name = "Energy", Description = "Energy % モードで残すエネルギーの割合。これを超える最小の Rank を使う", Order = 2)]
    [AnimationSlider("F2", "%", 0, 100)]
    public Animation Energy { get; } = new(90, 0, 100);

    [Display(GroupName = Group, Name = "Channels", Description = "R・G・B を別々に分解 / 輝度だけを分解して色の差は元のまま / R | G | B を横に並べた 1 つの行列にする（3 色が縦の模様を共有する）", Order = 3)]
    [EnumComboBox]
    public SvdrankChannels Channels { get => channels; set => Set(ref channels, value); }
    SvdrankChannels channels = SvdrankChannels.Separate;

    [Display(GroupName = Group, Name = "Center", Description = "列ごとの平均を引いてから分解し、後で足し戻す（Subtract column means (PCA)、行を標本とみなした PCA と同じ）", Order = 4)]
    [ToggleSlider]
    public bool Center { get => center; set => Set(ref center, value); }
    bool center = false;

    [Display(GroupName = Group, Name = "View", Description = "結果 / 捨てた残り（元 − 近似、0.5 が中間のグレー）/ k 番目の成分だけ（0.5 が 0）/ 特異値のグラフ", Order = 5)]
    [EnumComboBox]
    public SvdrankView View { get => view; set => Set(ref view, value); }
    SvdrankView view = SvdrankView.Result;

    [Display(GroupName = Group, Name = "Mix", Description = "元画像との混ぜ具合（乗算済みの空間で混ぜる）。0 で無効（恒等）", Order = 6)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Mix { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Alpha", Description = "アルファは元のまま / アルファも分解する（0〜1 に収める）", Order = 7)]
    [EnumComboBox]
    public SvdrankAlphaMode Alpha { get => alpha; set => Set(ref alpha, value); }
    SvdrankAlphaMode alpha = SvdrankAlphaMode.Keep;

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new SvdrankProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Rank, Energy, Mix];
}
