#!/usr/bin/env python3
"""Writes the speed tables from bench.py's JSON.

    tables.py results.json

docs/speed.md gets a summary and every pattern of every effect;
tracks/*/README.md get their own table between the speed markers.
"""
import json
import re
import statistics
import sys
from pathlib import Path

import cases

ROOT = Path(__file__).resolve().parents[2]
BEGIN, END = "<!-- speed:begin -->", "<!-- speed:end -->"
HOW = """1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、Intel Xeon 2.3 GHz（Linux の仮想マシン）の 4 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。出力は全パターンで旧版とバイト単位で同じ（BGRA8 と RGBA32F の計 7 入力で確認）。"""
FIRST = """「変更直後」は、設定を変えた直後の 1 枚の時間。このエフェクトは設定が同じ間、前のフレームで作った表を使い回すので、
続けて処理するとき（左側の列）と分けて測っています。"""

NOTES = {"37_stepprint": "「In place,not held」は対象外のフレームで何も計算しない場合（約 0.04 ms）。"
                         "200 回ずつ測り直すと 1.00× で、差は計測の揺れです。"}


def ms(v):
    return f"{v:.2f}"


def table(track, rows):
    first = "new_first" in rows[0]
    out = ["| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |", "|---|--:|--:|--:|--:|"]
    if first:
        out = [out[0] + " 変更直後: 旧 Rust | 変更直後: 新 Rust | 変更直後: 倍率 |", out[1] + "--:|--:|--:|"]
    for r in rows:
        name = "既定値" if r["case"] == "default" else r["case"].replace("|", "\\|")
        line = f"| {name} | {ms(r['old'])} | {ms(r['blood'])} | {ms(r['new'])} | **{r['old'] / r['new']:.2f}×** |"
        if first:
            line += f" {ms(r['old_first'])} | {ms(r['new_first'])} | **{r['old_first'] / r['new_first']:.2f}×** |"
        out.append(line)
    return "\n\n".join(([FIRST] if first else []) + ["\n".join(out)] + ([NOTES[track]] if track in NOTES else []))


def gmean(rows):
    return statistics.geometric_mean(r["old"] / r["new"] for r in rows)


def summary(results):
    out = ["| エフェクト | 旧 Rust | Blood | 新 Rust | 倍率（既定値） | 全パターンの倍率（最小〜最大、幾何平均） |",
           "|---|--:|--:|--:|--:|--:|"]
    for track, rows in results.items():
        d = rows[0]
        x = [r["old"] / r["new"] for r in rows]
        blood = ms(d["blood"]) if "blood" in d else "-"
        out.append(f"| [{track}](#{track}) | {ms(d['old'])} | {blood} | {ms(d['new'])} | **{x[0]:.2f}×** "
                   f"| {min(x):.2f}〜{max(x):.2f}×、{gmean(rows):.2f}×（{len(rows)}） |")
    return "\n".join(out)


def main():
    data = json.loads(Path(sys.argv[1]).read_text())
    missing = [t for t in cases.EFFECTS if [r["case"] for r in data.get(t, [])] != [n for n, _ in cases.cases(t)]]
    if missing:
        sys.exit(f"patterns missing: {missing}")
    results = {t: data[t] for t in cases.EFFECTS}
    rows = [r for v in results.values() for r in v]
    slower = [f"{t} {r['case']}" for t, v in results.items() for r in v if r["new"] > r["old"]]
    doc = [
        "# 速度（書き直し前と後）\n",
        "全エフェクトの計算の中心を Rust → [Blood](../blood/README.md) → Rust と書き直した前後の比較です。\n",
        HOW + "\n",
        "- **旧 Rust**: 書き直し前（コミット `0b223c4`）",
        "- **Blood**: 旧 Rust の重い計算だけを Blood 版に差し替えたもの（設計の途中段階。配布はしない）",
        "- **新 Rust**: その設計を Rust に戻したもの。配布する DLL はこれ\n",
        "15・48・49・75・86 の Blood 版は計算の一部だけを差し替えた試作で、旧 Rust とほぼ同じ速さです。"
        "この 5 本の伸びの大部分は、Rust に戻してからの改良（行ごとに流す、画像の変換をまとめる、要らない計算を省くなど）によるものです。\n",
        "GPU に対応したエフェクトは、GPU が無いときの CPU 計算を測っています（GPU のシェーダーは変えていません）。",
        "速度は CPU によって変わります。新 Rust は AVX2 の無い CPU でも動きますが、その場合の伸びは小さくなります。\n",
        "## まとめ\n",
        f"{len(results)} エフェクト、{len(rows)} パターン。倍率の幾何平均は {gmean(rows):.2f}×。"
        f"旧版より遅いパターンは {len(slower)} 個{'（' + '、'.join(slower) + '。下の注記を参照）' if slower else ''}。\n",
        summary(results) + "\n",
    ]
    for track, r in results.items():
        doc += [f"## {track}\n", table(track, r) + "\n"]
        readme = ROOT / "tracks" / track / "README.md"
        text = readme.read_text() if readme.exists() else f"# {track}\n"
        block = f"{BEGIN}\n## 速度（書き直し前と後）\n\n{HOW}\n\n{table(track, r)}\n{END}"
        if BEGIN in text:
            text = re.sub(re.escape(BEGIN) + ".*?" + re.escape(END), lambda _: block, text, flags=re.S)
        else:
            text = text.rstrip("\n") + "\n\n" + block + "\n"
        readme.write_text(text)
    (ROOT / "docs/speed.md").write_text("\n".join(doc))


if __name__ == "__main__":
    main()
