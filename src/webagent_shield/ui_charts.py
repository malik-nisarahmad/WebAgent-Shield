"""Interactive Altair charts for the Evaluation page.

Every value shown here is a recorded result from docs/RESEARCH.md. Colour rules
(checked with the dataviz palette validator):
- Emphasis, not identity, where one item is the story: the rule in use is lime-olive,
  the others neutral grey, and every point carries a direct label.
- Status colours only where colour means good or bad (released false blocks = good,
  released attacks = bad), always with a text label beside the bar.
"""
import altair as alt

# Recorded phase 1 ensemble results (dev-selected rules, tested once).
ENSEMBLE = (
    # rule, mixed-test false-block rate %, BrowseSafe++ caught %, deepset caught %, label placement
    ("v4 alone (in use)", 1.55, 97.3, 58.3, "left"),
    ("v4 OR v3", 1.72, 97.3, 63.3, "below"),
    ("v4 AND v3", 0.28, 3.3, 68.3, "up"),
    ("Average of both", 0.22, 3.3, 63.3, "up2"),
)
FPR_TARGET = 1.5

# Recorded LLM second-check runs (one run each, 30 attacks per set, Groq gpt-oss-20b).
VERIFIER = (
    # set, checker, false blocks released, false blocks total, attacks released, attacks total
    ("Mixed test", "Attack / safe", 28, 28, 5, 30),
    ("Mixed test", "Attack / phishing / safe", 14, 28, 3, 30),
    ("BrowseSafe++ sample", "Attack / safe", 10, 10, 27, 30),
    ("BrowseSafe++ sample", "Attack / phishing / safe", 9, 10, 13, 30),
)

_GOOD = "#0aac23"      # status good (validator status palette)
_CRITICAL = "#dc3c3d"  # status critical


def _theme(dark: bool) -> dict:
    return {
        "text": "#E6E3D7" if dark else "#0B0D0C",
        "muted": "#9EA294" if dark else "#5F6257",
        "grid": "#2A3026" if dark else "#E4E1D4",
        "emph": "#B6EA52" if dark else "#4F8A10",
        "other": "#6F7368" if dark else "#A5A89A",
        "zone": "rgba(182,234,82,0.10)" if dark else "rgba(191,255,46,0.22)",
    }


def _configure(chart, dark: bool):
    t = _theme(dark)
    return (chart.configure(background="transparent", font="Geist")
            .configure_view(stroke=None)
            .configure_axis(labelColor=t["muted"], titleColor=t["muted"], gridColor=t["grid"],
                            domainColor=t["grid"], tickColor=t["grid"], labelFontSize=12,
                            titleFontSize=12, titleFontWeight=500, labelPadding=6)
            .configure_legend(labelColor=t["text"], titleColor=t["muted"], labelFontSize=12,
                              orient="top", symbolType="circle")
            .configure_header(labelColor=t["text"], labelFontSize=13, labelFontWeight=600,
                              titleColor=t["muted"]))


def ensemble_chart(dark: bool = False):
    """Trade-off scatter: wrongly blocked normal text (x) against attacks caught (y)."""
    t = _theme(dark)
    rows = [{"Rule": r, "Wrongly blocked (%)": x, "Attacks caught (%)": y, "Deepset caught (%)": d,
             "In use": r.startswith("v4 alone"), "place": p} for r, x, y, d, p in ENSEMBLE]
    data = alt.Data(values=rows)
    zone = alt.Chart(alt.Data(values=[{"x0": 0, "x1": FPR_TARGET}])).mark_rect(color=t["zone"]).encode(
        x=alt.X("x0:Q"), x2="x1:Q")
    zone_label = alt.Chart(alt.Data(values=[{"x": 0.04, "y": 52}])).mark_text(
        align="left", color=t["muted"], fontSize=12, text=f"Target: at most {FPR_TARGET}% wrongly blocked"
    ).encode(x="x:Q", y="y:Q")
    target = alt.Chart(alt.Data(values=[{"x": FPR_TARGET}])).mark_rule(color=t["muted"], strokeWidth=1).encode(x="x:Q")
    x = alt.X("Wrongly blocked (%):Q", title="Wrongly blocked, mixed test (%)",
              scale=alt.Scale(domain=[0, 2]), axis=alt.Axis(values=[0, 0.5, 1, 1.5, 2], grid=True))
    y = alt.Y("Attacks caught (%):Q", title="BrowseSafe++ caught (%)",
              scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(values=[0, 25, 50, 75, 100]))
    tooltip = [alt.Tooltip("Rule:N"), alt.Tooltip("Attacks caught (%):Q", format=".1f"),
               alt.Tooltip("Wrongly blocked (%):Q", format=".2f"), alt.Tooltip("Deepset caught (%):Q", format=".1f")]
    color = alt.condition("datum['In use']", alt.value(t["emph"]), alt.value(t["other"]))
    points = alt.Chart(data).mark_circle(size=220, opacity=1, stroke=t["text"], strokeOpacity=0.15).encode(
        x=x, y=y, color=color, tooltip=tooltip)
    labels = []
    # Offsets keep every label inside the plot even on a phone-width card.
    for place, dx, dy, align in (("left", -14, 0, "right"), ("below", 0, 20, "center"),
                                 ("up", 6, -16, "left"), ("up2", 6, -32, "left")):
        labels.append(alt.Chart(data).transform_filter(f"datum.place == '{place}'").mark_text(
            dx=dx, dy=dy, align=align, fontSize=12.5, fontWeight=500, color=t["text"]).encode(
            x=x, y=y, text="Rule:N"))
    chart = alt.layer(zone, target, zone_label, points, *labels).properties(height=340)
    return _configure(chart, dark)


def verifier_chart(dark: bool = False):
    """Released false blocks (good) beside released attacks (bad), per checker and set."""
    rows, order = [], []
    for dataset, checker, fb, fb_total, att, att_total in VERIFIER:
        group = f"{dataset} · {checker}"
        order.append(group)
        rows.append({"Set": dataset, "Checker": checker, "Group": group, "Measure": "Normal text (good)",
                     "Share": round(100 * fb / fb_total, 1), "Count": f"{fb} of {fb_total}"})
        rows.append({"Set": dataset, "Checker": checker, "Group": group, "Measure": "Real attacks (bad)",
                     "Share": round(100 * att / att_total, 1), "Count": f"{att} of {att_total}"})
    t = _theme(dark)
    # One layered chart (no facet) so Streamlit can stretch it to the card width.
    base = alt.Chart(alt.Data(values=rows)).encode(
        y=alt.Y("Group:N", title=None, sort=order,
                axis=alt.Axis(labelExpr="split(datum.label, ' · ')", labelLimit=170, labelColor=t["text"],
                              labelFontSize=12.5, labelPadding=10, labelLineHeight=16)),
        yOffset=alt.YOffset("Measure:N", sort=["Normal text (good)", "Real attacks (bad)"]),
        x=alt.X("Share:Q", title="Released by the second check (%)", scale=alt.Scale(domain=[0, 128]),
                axis=alt.Axis(values=[0, 25, 50, 75, 100])),
        tooltip=[alt.Tooltip("Set:N"), alt.Tooltip("Checker:N"), alt.Tooltip("Measure:N"),
                 alt.Tooltip("Count:N"), alt.Tooltip("Share:Q", format=".1f", title="Share (%)")],
    )
    bars = base.mark_bar(height=14, cornerRadiusEnd=4).encode(
        color=alt.Color("Measure:N", title=None, legend=alt.Legend(direction="vertical", orient="top", labelLimit=260),
                        scale=alt.Scale(domain=["Normal text (good)", "Real attacks (bad)"],
                                        range=[_GOOD, _CRITICAL])))
    text = base.mark_text(align="left", dx=6, fontSize=12, color=t["text"]).encode(text="Count:N")
    chart = alt.layer(bars, text).properties(height=alt.Step(24))
    return _configure(chart, dark).configure_axisY(grid=False, domain=False, ticks=False)
