"""
Onglet « C12 vs C34 » : figure 2 de l'article (déformation médiane par plan en fonction du temps),
un panneau par cube, avec sélection des segments par cases à cocher et enveloppes optionnelles.

Contrairement aux autres onglets, il ne dépend ni du cube choisi ni des filtres de la barre latérale :
il charge lui-même les deux CSV.

À chaque date retenue et pour chaque plan (8, 16 ou 30 mm de la face XY la plus proche, cœur des
segments traversants Z), la courbe est la médiane de tous les points des segments cochés de ce plan.
L'enveloppe (optionnelle) donne la dispersion de ces points : quantiles p5–p95, p25–p75 ou min–max.
Les points hors du cube (bouts de fibre) sont ignorés.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from data_prep import CUBE_SIDE_M

CUBES = {"C12": "data/profils_3d_C12.csv", "C34": "data/profils_3d_C34.csv"}
EXCLUS = {"C12": ["s6", "s7", "s8", "s9", "s10", "s11", "s12"], "C34": []}   # couche faiblement carbonatée de C12 (§ 5.5)
PLANS = ["8 mm", "16 mm", "30 mm", "cœur"]
OPACITE = {"8 mm": 1.0, "16 mm": 0.75, "30 mm": 0.5, "cœur": 0.3}           # plus foncé = plus près de la face
ENVELOPPES = {"aucune": None, "p25–p75 (interquartile)": (0.25, 0.75), "p5–p95": (0.05, 0.95), "min–max": (0.0, 1.0)}
JOURS_CIBLES = [1, 4, 7, 14, 22, 28, 42, 54, 74, 88, 98, 110]               # dates de la figure 2 (plus proches disponibles)
DEMI_COEUR_MM = 10.0

# charte graphique (proche des figures de l'article : simple_white, Times, cadre noir)
COULEUR = "#1f5fa8"          # côté fond (Z < 50 mm) et cœur
COULEUR_REMPL = "#c0392b"    # côté remplissage (Z > 50 mm), si les côtés sont séparés
FONT_FAMILY = "Times New Roman"
FONT_SIZE = 18


def plan_segment(axe, plan_nominal):
    return "cœur" if axe == "Z" or pd.isna(plan_nominal) else f"{int(plan_nominal)} mm"


def table_segments(df):
    """Une ligne par segment : axe, plan, côté (face XY la plus proche), distance à cette face (mm)."""
    L = CUBE_SIDE_M
    t = df.groupby("segment").agg(axe=("axe_mesure", "first"), plan_nominal=("plan_profondeur_mm", "first"),
                                  Z=("Z_m", "median")).reset_index()
    t["plan"] = [plan_segment(a, p) for a, p in zip(t["axe"], t["plan_nominal"])]
    t["dist_mm"] = (np.minimum(t["Z"], L - t["Z"]) * 1000).round(1)
    t["cote"] = np.where(t["plan"] == "cœur", "", np.where(t["Z"] < L / 2, "fond", "rempl."))
    return t.sort_values("segment", key=lambda s: s.str[1:].astype(int)).reset_index(drop=True)


def dates_proches(temps, cibles):
    """Dates disponibles les plus proches des jours cibles (sans doublon)."""
    temps = np.sort(np.unique(temps))
    return sorted({float(temps[np.argmin(np.abs(temps - c))]) for c in cibles})


def series(df, segments, quantiles, dates=None, par_cote=False):
    """Tableau long (plan, cote, t_j, med, bas, haut, n) : statistiques par plan (et par côté si par_cote) et par date.
    cote = « rempl. » pour les segments X/Y situés à Z > 50 mm (moitié côté face de remplissage), « fond » sinon ;
    le cœur des segments traversants Z est toujours « fond »."""
    L, m = CUBE_SIDE_M, 5e-4
    d = df[df["segment"].isin(segments) & df["valeur_microdefs"].notna()]
    if dates is not None:
        d = d[d["temps_ecoule_j"].round(6).isin(np.round(dates, 6))]
    dans = ((d[["X_m", "Y_m", "Z_m"]] >= -m) & (d[["X_m", "Y_m", "Z_m"]] <= L + m)).all(axis=1)
    coeur = (d["axe_mesure"] != "Z") | ((d["Z_m"] - L / 2).abs() < DEMI_COEUR_MM / 1000)
    d = d[dans & coeur]
    if d.empty:
        return pd.DataFrame(columns=["plan", "cote", "t_j", "med", "bas", "haut", "n"])
    d = d.assign(plan=[plan_segment(a, p) for a, p in zip(d["axe_mesure"], d["plan_profondeur_mm"])])
    z_seg = d.groupby("segment")["Z_m"].transform("median")
    rempl = par_cote & (d["axe_mesure"] != "Z") & (z_seg > L / 2)
    d = d.assign(cote=np.where(rempl, "rempl.", "fond"))
    q = quantiles or (0.5, 0.5)
    g = d.groupby(["plan", "cote", "temps_ecoule_j"])["valeur_microdefs"]
    out = pd.DataFrame({"med": g.median(), "bas": g.quantile(q[0]), "haut": g.quantile(q[1]), "n": g.size()})
    return out.reset_index().rename(columns={"temps_ecoule_j": "t_j"})


@st.cache_data(show_spinner=False, max_entries=16)
def _series_cache(_df, cube, segments, quantiles, dates, par_cote):
    return series(_df, list(segments), quantiles, None if dates is None else list(dates), par_cote)


def _ecarter(points, ecart_min):
    """Décale verticalement les étiquettes de fin de courbe pour qu'elles ne se chevauchent pas."""
    ordre = sorted(range(len(points)), key=lambda i: points[i][1])
    ys = [points[i][1] for i in ordre]
    for k in range(1, len(ys)):
        ys[k] = max(ys[k], ys[k - 1] + ecart_min)
    decalage = (sum(points[i][1] for i in ordre) - sum(ys)) / len(ys)   # recentre le groupe
    out = list(points)
    for k, i in enumerate(ordre):
        out[i] = (points[i][0], ys[k] + decalage)
    return out


def _rgba(hexa, a):
    h = hexa.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a:.3f})"


def figure(series_par_cube, avec_env, marqueurs, etiquettes, tmax):
    """Deux panneaux côte à côte (C12 | C34), axe des ordonnées commun."""
    cubes = list(series_par_cube)
    fig = make_subplots(rows=1, cols=len(cubes), shared_yaxes=True, horizontal_spacing=0.10)
    valeurs = pd.concat([s["med"] for s in series_par_cube.values() if not s.empty])
    ecart_min = 0.05 * float(valeurs.max() - valeurs.min() or 1.0)   # écart vertical minimal entre étiquettes
    for j, cube in enumerate(cubes, start=1):
        s = series_par_cube[cube]
        fins = []
        for plan, cote in [(p, c) for p in PLANS for c in ("fond", "rempl.")]:
            g = s[(s["plan"] == plan) & (s["cote"] == cote)].sort_values("t_j")
            if g.empty:
                continue
            a = OPACITE[plan]
            couleur = COULEUR_REMPL if cote == "rempl." else COULEUR
            nom = plan + (" (rempl.)" if cote == "rempl." else "")
            if avec_env:
                fig.add_trace(go.Scatter(x=g["t_j"], y=g["haut"], mode="lines", line=dict(width=0), hoverinfo="skip",
                                         showlegend=False), row=1, col=j)
                fig.add_trace(go.Scatter(x=g["t_j"], y=g["bas"], mode="lines", line=dict(width=0), fill="tonexty",
                                         fillcolor=_rgba(couleur, 0.12 * a + 0.03), hoverinfo="skip", showlegend=False),
                              row=1, col=j)
            fig.add_trace(go.Scatter(
                x=g["t_j"], y=g["med"], mode="lines+markers" if marqueurs else "lines", name=nom,
                line=dict(color=_rgba(couleur, a), width=2.5), marker=dict(color=_rgba(couleur, a), size=7),
                customdata=np.c_[g["n"]], showlegend=False,
                hovertemplate=f"{cube}, {nom}<br>j %{{x:.1f}} : %{{y:.0f}} µε<br>n = %{{customdata[0]}}<extra></extra>"),
                row=1, col=j)
            if etiquettes:
                e = g.iloc[-1]
                fins.append((float(e["t_j"]), float(e["med"]), f"{nom} {e['med']:.0f}".replace("-", "−"), couleur))
        if etiquettes and fins:
            for (x, y), (_, _, texte, coul) in zip(_ecarter([(x, y) for x, y, _, _ in fins], ecart_min), fins):
                fig.add_annotation(x=x, y=y, text=texte, xanchor="left", yanchor="middle", xshift=8, showarrow=False,
                                   row=1, col=j, font=dict(family=FONT_FAMILY, size=FONT_SIZE - 4,
                                                           color=coul if coul == COULEUR_REMPL else "black"))
        fig.add_annotation(text=cube, xref=f"x{'' if j == 1 else j} domain", yref=f"y{'' if j == 1 else j} domain", x=0.02, y=0.98,
                           xanchor="left", yanchor="top", showarrow=False,
                           font=dict(family=FONT_FAMILY, size=FONT_SIZE + 2, color="black"))
    if any((s["cote"] == "rempl.").any() for s in series_par_cube.values() if not s.empty):
        fig.add_annotation(text=f"<span style='color:{COULEUR}'>━ côté fond (Z < 50 mm)</span>   "
                                f"<span style='color:{COULEUR_REMPL}'>━ côté remplissage (Z > 50 mm)</span>",
                           xref="paper", yref="paper", x=0, y=1.0, xanchor="left", yanchor="bottom", showarrow=False,
                           font=dict(family=FONT_FAMILY, size=FONT_SIZE - 3))
    xmax = 28 * np.ceil(tmax / 28)
    fig.update_xaxes(showline=True, linewidth=2, linecolor="black", mirror=True, ticks="outside", showgrid=False,
                     tickmode="array", tickvals=list(np.arange(0, xmax + 1, 28)), range=[0, xmax * ((1.40 if any((s["cote"] == "rempl.").any() for s in series_par_cube.values() if not s.empty) else 1.22) if etiquettes else 1.02)],
                     title_text="Temps d'exposition au CO₂ (j)")
    fig.update_yaxes(showline=True, linewidth=2, linecolor="black", mirror=True, ticks="outside",
                     showgrid=True, gridcolor="rgba(0,0,0,0.12)", zeroline=True, zerolinecolor="black", zerolinewidth=1)
    cols_y = ["med", "bas", "haut"] if avec_env else ["med"]
    tout = pd.concat([s[cols_y].stack() for s in series_par_cube.values() if not s.empty])
    etendue = float(tout.max() - tout.min() or 1.0)
    fig.update_yaxes(range=[float(tout.min()) - 0.05 * etendue, float(tout.max()) + 0.15 * etendue])  # place pour C12 / C34
    fig.update_yaxes(title_text="Déformation médiane (µε)", row=1, col=1)
    fig.update_layout(template="simple_white", height=580, margin=dict(l=90, r=30, t=50, b=70),
                      font=dict(family=FONT_FAMILY, size=FONT_SIZE, color="black"), hovermode="closest")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.12)")   # simple_white masque la grille : on la rétablit
    return fig


def _cases_a_cocher(cube, t, cle, tout_cocher=False):
    """Cases à cocher par plan ; retourne la liste des segments cochés."""
    st.markdown(f"**{cube}**")
    choisis = []
    for plan in PLANS:
        lignes = t[t["plan"] == plan]
        if lignes.empty:
            continue
        cols = st.columns([1.1] + [1] * 4)
        cols[0].markdown(f"*{plan}*")
        for k, r in enumerate(lignes.itertuples()):
            info = f"{r.axe}" + (f", {r.cote} {r.dist_mm:g} mm" if r.cote else "")
            if cols[1 + k % 4].checkbox(r.segment, value=tout_cocher or r.segment not in EXCLUS[cube], key=f"{cle}_{cube}_{r.segment}",
                                        help=info):
                choisis.append(r.segment)
    return choisis


def render(get_data, sg):
    st.subheader("Déformation médiane par plan — C12 et C34 (figure 2)")
    st.markdown("""
Cet onglet charge **les deux cubes** et ignore le cube et les filtres de la barre latérale.
À chaque date, la courbe d'un plan est la médiane de tous les points des segments cochés de ce plan ;
« cœur » = segments traversants Z, |Z − 50| < 10 mm. Plus la courbe est foncée, plus le plan est proche
de la face exposée. L'enveloppe donne la dispersion des points (elle inclut les pics de fissure et les creux près des faces).
""")
    dfs = {c: get_data(p) for c, p in CUBES.items()}
    tabs = {c: table_segments(d) for c, d in dfs.items()}

    with st.expander("☑️ Segments pris en compte", expanded=True):
        par_cote = st.checkbox("Distinguer en rouge le côté remplissage (segments X/Y à Z > 50 mm : s4–s12)", value=True,
                               key="cmp_cote")
        st.caption("Survoler une case : axe mesuré, côté (fond Z = 0 / remplissage Z = 100) et distance à la face XY. "
                   "Côté remplissage distingué : tous les segments sont cochés par défaut ; sinon, C12 s6–s12 sont "
                   "exclus (section 5.5).")
        col_a, col_b = st.columns(2)
        with col_a:
            sel_c12 = _cases_a_cocher("C12", tabs["C12"], "cmp" + ("r" if par_cote else ""), par_cote)
        with col_b:
            sel_c34 = _cases_a_cocher("C34", tabs["C34"], "cmp" + ("r" if par_cote else ""), par_cote)
    sel = {"C12": sel_c12, "C34": sel_c34}

    c1, c2, c3, c4 = st.columns(4)
    env_nom = c1.selectbox("Enveloppe", list(ENVELOPPES), index=0, key="cmp_env")
    choix_dates = c2.radio("Dates", ["12 dates (figure 2)", "toutes"], horizontal=True, key="cmp_dates")
    marqueurs = c3.checkbox("Marqueurs", value=choix_dates.startswith("12"), key="cmp_marq")
    etiquettes = c4.checkbox("Valeur finale en étiquette", value=True, key="cmp_etiq")

    q = ENVELOPPES[env_nom]
    par_cube = {}
    for c in CUBES:
        dates = tuple(dates_proches(dfs[c]["temps_ecoule_j"].dropna(), JOURS_CIBLES)) if choix_dates.startswith("12") else None
        par_cube[c] = _series_cache(dfs[c], c, tuple(sel[c]), q, dates, par_cote)
    if all(s.empty for s in par_cube.values()):
        st.info("Aucun segment coché.")
        return
    tmax = max(float(s["t_j"].max()) for s in par_cube.values() if not s.empty)
    st.plotly_chart(figure(par_cube, q is not None, marqueurs, etiquettes, tmax), width="stretch", key="plot_cmp",
                    config={"toImageButtonOptions": {"format": "svg", "filename": "figure2_C12_C34"}})
    st.caption("Icône appareil photo : export SVG. C34 s1 n'a plus de données après ≈ 54 j. "
               "Le plan 8 mm regroupe les segments à 5,5 et 8 mm de la face XY, le plan 16 mm ceux à 13,5 et 16 mm.")

    tab = pd.concat([s.assign(cube=c) for c, s in par_cube.items()], ignore_index=True)
    st.download_button("⬇️ Séries (CSV)", tab.to_csv(index=False, sep=";").encode("utf-8"),
                       file_name="figure2_C12_C34.csv", mime="text/csv")
    with st.expander("📜 Script Python reproductible (notebook)"):
        st.code(sg.gen_comparaison_cubes(sel["C12"], sel["C34"], q, choix_dates.startswith("12"), marqueurs, etiquettes,
                                         par_cote),
                language="python")
