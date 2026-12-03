"""
Onglet « C12 vs C34 » : évolution temporelle de la déformation pour une sélection de segments des DEUX cubes,
sur une même figure, avec enveloppes optionnelles.

Contrairement aux autres onglets, il ne dépend pas du cube choisi dans la barre latérale ni des filtres de la barre
latérale : il charge lui-même les deux CSV et a ses propres réglages.

Deux modes :
  - « Par plan » : à chaque date, statistique sur tous les points des segments sélectionnés d'un même plan
    (8, 16 ou 30 mm de la face XY la plus proche ; segments traversants Z à part), comme la figure 2 de l'article ;
  - « Par segment » : une courbe par segment.
Statistique centrale : médiane. Enveloppe : quantiles des points à chaque date (p5–p95, p25–p75 ou min–max).
Les points hors du cube (bouts de fibre) sont ignorés.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from data_prep import CUBE_SIDE_M

CUBES = {"C12": "data/profils_3d_C12.csv", "C34": "data/profils_3d_C34.csv"}
EXCLUS_C12 = ["s6", "s7", "s8", "s9", "s10", "s11", "s12"]   # couche faiblement carbonatée (section 5.5)
ENVELOPPES = {"aucune": None, "p5–p95": (0.05, 0.95), "p25–p75 (interquartile)": (0.25, 0.75), "min–max": (0.0, 1.0)}
COULEUR_PLAN = {"8 mm": "#b2182b", "16 mm": "#ef8a62", "30 mm": "#67a9cf", "traversant Z": "#2166ac"}
TIRET_CUBE = {"C12": "solid", "C34": "dash"}
DEMI_COEUR_MM = 10.0


def _plan(row):
    if row["axe_mesure"] == "Z" or pd.isna(row["plan_profondeur_mm"]):
        return "traversant Z"
    return f"{int(row['plan_profondeur_mm'])} mm"


def table_segments(df):
    """Une ligne par segment : axe, plan, côté (face XY la plus proche), distance à cette face (mm)."""
    L = CUBE_SIDE_M
    t = df.groupby("segment").agg(axe_mesure=("axe_mesure", "first"), plan_profondeur_mm=("plan_profondeur_mm", "first"),
                                  Z=("Z_m", "median")).reset_index()
    t["plan"] = t.apply(_plan, axis=1)
    t["dist_mm"] = (np.minimum(t["Z"], L - t["Z"]) * 1000).round(1)
    t["cote"] = np.where(t["plan"] == "traversant Z", "—", np.where(t["Z"] < L / 2, "fond (Z=0)", "rempl. (Z=100)"))
    return t.sort_values("segment", key=lambda s: s.str[1:].astype(int)).reset_index(drop=True)


def points_utiles(df, coeur_z):
    """Points dans le cube ; pour les segments traversants Z, seulement le cœur si coeur_z."""
    L, m = CUBE_SIDE_M, 5e-4
    dans = ((df[["X_m", "Y_m", "Z_m"]] >= -m) & (df[["X_m", "Y_m", "Z_m"]] <= L + m)).all(axis=1)
    if coeur_z:
        trav = df["axe_mesure"] == "Z"
        dans &= ~trav | ((df["Z_m"] - L / 2).abs() < DEMI_COEUR_MM / 1000)
    return df[dans & df["valeur_microdefs"].notna()]


def series(df, cube, segments, mode, coeur_z, quantiles, tmin, tmax):
    """Tableau long (cube, courbe, plan, t_j, med, bas, haut, n) pour un cube."""
    d = df[df["segment"].isin(segments) & df["temps_ecoule_j"].between(tmin, tmax)]
    d = points_utiles(d, coeur_z)
    if d.empty:
        return pd.DataFrame()
    t = table_segments(df).set_index("segment")
    d = d.assign(plan=d["segment"].map(t["plan"]))
    cle = "plan" if mode == "Par plan" else "segment"
    q = quantiles or (0.5, 0.5)
    g = d.groupby([cle, "temps_ecoule_j"])["valeur_microdefs"]
    out = pd.DataFrame({"med": g.median(), "bas": g.quantile(q[0]), "haut": g.quantile(q[1]), "n": g.size()}).reset_index()
    out = out.rename(columns={"temps_ecoule_j": "t_j", cle: "courbe"})
    out["plan"] = out["courbe"] if mode == "Par plan" else out["courbe"].map(t["plan"])
    out.insert(0, "cube", cube)
    return out


@st.cache_data(show_spinner=False, max_entries=8)
def _series_cache(_df, cube, segments, mode, coeur_z, quantiles, tmin, tmax):
    return series(_df, cube, list(segments), mode, coeur_z, quantiles, tmin, tmax)


def _rgba(hexa, a):
    h = hexa.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def figure(s, mode, racine_t, avec_env):
    fig = go.Figure()
    pal = px.colors.qualitative.Dark24
    courbes = list(dict.fromkeys(zip(s["cube"], s["courbe"])))
    for k, (cube, courbe) in enumerate(courbes):
        g = s[(s["cube"] == cube) & (s["courbe"] == courbe)].sort_values("t_j")
        x = np.sqrt(g["t_j"].clip(lower=0)) if racine_t else g["t_j"]
        coul = COULEUR_PLAN.get(courbe, "#444444") if mode == "Par plan" else pal[k % len(pal)]
        nom = f"{cube} · {courbe}" + ("" if mode == "Par plan" else f" ({g['plan'].iloc[0]})")
        if avec_env:
            fig.add_trace(go.Scatter(x=x, y=g["haut"], mode="lines", line=dict(width=0), hoverinfo="skip",
                                     showlegend=False, legendgroup=nom))
            fig.add_trace(go.Scatter(x=x, y=g["bas"], mode="lines", line=dict(width=0), fill="tonexty",
                                     fillcolor=_rgba(coul, 0.15), hoverinfo="skip", showlegend=False, legendgroup=nom))
        fig.add_trace(go.Scatter(x=x, y=g["med"], mode="lines", name=nom, legendgroup=nom,
                                 line=dict(color=coul, width=2, dash=TIRET_CUBE[cube]),
                                 customdata=np.c_[g["t_j"], g["n"]],
                                 hovertemplate="t = %{customdata[0]:.1f} j<br>médiane = %{y:.0f} µε<br>n = %{customdata[1]}"))
    fig.add_hline(y=0, line=dict(color="black", width=0.8))
    fig.update_layout(xaxis_title="√t (j^0,5)" if racine_t else "Temps d'exposition au CO₂ (j)",
                      yaxis_title="Déformation (µε)", height=600, hovermode="closest",
                      legend=dict(font=dict(size=10)))
    return fig


def render(get_data, sg):
    st.subheader("Comparaison C12 / C34 : évolution temporelle par plan ou par segment")
    st.markdown("""
Cet onglet charge **les deux cubes** et ignore le cube et les filtres de la barre latérale.
Trait plein : C12 ; tirets : C34. En mode « Par plan », la médiane porte sur tous les points des segments
sélectionnés du plan à chaque date (comme la figure 2 de l'article). L'enveloppe donne la dispersion des points
à chaque date : elle inclut les pics de fissure (côté positif) et les creux près des faces (côté négatif).
""")
    dfs = {c: get_data(p) for c, p in CUBES.items()}
    tabs = {c: table_segments(d) for c, d in dfs.items()}

    c1, c2, c3 = st.columns([1.2, 1, 1])
    mode = c1.radio("Regroupement", ["Par plan", "Par segment"], horizontal=True, key="cmp_mode")
    env_nom = c2.selectbox("Enveloppe", list(ENVELOPPES), index=1, key="cmp_env")
    racine_t = c3.radio("Axe des temps", ["t", "√t"], horizontal=True, key="cmp_t") == "√t"
    c4, c5, c6 = st.columns([1.2, 1, 1])
    coeur_z = c4.checkbox(f"Segments traversants Z : cœur seulement (|Z − 50| < {DEMI_COEUR_MM:.0f} mm)", value=True,
                          key="cmp_coeur")
    excl = c5.checkbox("Exclure C12 s6–s12 (section 5.5)", value=True, key="cmp_excl")
    t_all = pd.concat([d["temps_ecoule_j"] for d in dfs.values()])
    tmin, tmax = c6.slider("Intervalle (j)", float(np.floor(t_all.min())), float(np.ceil(t_all.max())),
                           (float(np.floor(t_all.min())), float(np.ceil(t_all.max()))), step=1.0, key="cmp_tlim")

    sel = {}
    cols = st.columns(2)
    for col, (cube, t) in zip(cols, tabs.items()):
        lab = {r.segment: f"{r.segment} · {r.axe_mesure} · {r.plan}" + (f" · {r.cote} ({r.dist_mm:g} mm)" if r.cote != "—" else "")
               for r in t.itertuples()}
        defaut = [s for s in t["segment"] if not (excl and cube == "C12" and s in EXCLUS_C12)]
        sel[cube] = col.multiselect(f"Segments {cube}", list(t["segment"]), default=defaut, format_func=lab.get,
                                    key=f"cmp_sel_{cube}")
    if excl:
        sel["C12"] = [s for s in sel["C12"] if s not in EXCLUS_C12]

    q = ENVELOPPES[env_nom]
    s = pd.concat([_series_cache(dfs[c], c, tuple(sel[c]), mode, coeur_z, q, tmin, tmax) for c in CUBES if sel[c]],
                  ignore_index=True) if any(sel.values()) else pd.DataFrame()
    if s.empty:
        st.info("Aucun segment sélectionné (ou aucune donnée dans l'intervalle).")
        return
    st.plotly_chart(figure(s, mode, racine_t, q is not None), width="stretch", key="plot_cmp")
    st.caption("Points hors du cube ignorés. C34 s1 n'a plus de données après ≈ 54 j. "
               "Plans : 8 mm regroupe les segments à 5,5 et 8 mm de la face XY, 16 mm ceux à 13,5 et 16 mm.")
    st.download_button("⬇️ Séries (CSV)", s.to_csv(index=False, sep=";").encode("utf-8"),
                       file_name="comparaison_C12_C34.csv", mime="text/csv")
    with st.expander("📜 Script Python reproductible (notebook)"):
        st.code(sg.gen_comparaison_cubes(sel["C12"], sel["C34"], mode, coeur_z, q, racine_t, tmin, tmax),
                language="python")
