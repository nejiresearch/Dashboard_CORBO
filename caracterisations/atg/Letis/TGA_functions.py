import numpy as np
import pandas as pd
import re
from io import StringIO
from scipy.signal import savgol_filter


def compute_dtg(
    df: pd.DataFrame,
    window: int = 51,
    polyorder: int = 3,
    min_rate: float = 0.5,
) -> pd.DataFrame:
    """
    Calcule les dérivées thermogravimétriques (DTG) par filtre Savitzky-Golay.

    Ajoute deux colonnes au DataFrame :
        - DTG_t  [mg/s]  : dPoids/dt
        - DTG_T  [mg/°C] : dPoids/dT, calculée comme (dPoids/dt) / (dTs/dt)

    Pourquoi ce calcul ?
        La température n'est pas une variable d'échantillonnage uniforme :
        isotherme initiale, légère dérive ou refroidissement en début d'essai,
        palier éventuel... Dériver la masse avec un pas thermique *moyen*
        fausse l'échelle de DTG_T (ex. +20 % si l'essai débute par
        ~20 min d'isotherme). Ici, les deux dérivées sont prises par rapport
        au temps (axe régulier), puis divisées : dm/dT = (dm/dt)/(dT/dt).
        Ainsi, ∫ DTG_T dT redonne exactement la perte de masse de la TG.

    Paramètres
    ----------
    window    : nombre de points de la fenêtre Savitzky-Golay
                (impair, >= polyorder + 2)
    polyorder : degré du polynôme de lissage (3 est standard en ATG)
    min_rate  : vitesse de chauffe minimale [°C/min] en dessous de laquelle
                dm/dT n'a pas de sens (isotherme, refroidissement).
                DTG_T y vaut NaN. Défaut 0.5 °C/min.

    Colonne ajoutée en plus :
        - dTs/dt [°C/min] : vitesse de chauffe instantanée (contrôle)

    Valeurs typiques de `window` (1 point/s) :
        - 1 °C/min  → window=51  (~50 s = ~0.8 °C de fenêtre)
        - 5 °C/min  → window=21-31
        - 10 °C/min → window=11-21
        - 20 °C/min → window=7-11
    """
    if window % 2 == 0:
        raise ValueError("`window` doit être impair.")
    if window < polyorder + 2:
        raise ValueError("`window` doit être >= polyorder + 2.")

    # Identification des colonnes (robuste aux variantes de nommage)
    poids_col = next(c for c in df.columns if "Poids" in c)
    t_col     = next(c for c in df.columns if c.startswith("t ") or c == "t")
    ts_col    = next(c for c in df.columns if c.startswith("Ts"))

    poids = df[poids_col].values.astype(float)
    t     = df[t_col].values.astype(float)
    ts    = df[ts_col].values.astype(float)

    # Le filtre SG suppose un pas temporel constant : on le vérifie
    steps = np.diff(t)
    dt = float(np.median(steps))
    if np.max(np.abs(steps - dt)) > 0.01 * dt:
        raise ValueError(
            "Pas de temps non uniforme : rééchantillonner les données "
            "avant d'appeler compute_dtg()."
        )

    # Dérivées par rapport au temps (axe régulier)
    dm_dt = savgol_filter(poids, window_length=window, polyorder=polyorder,
                          deriv=1, delta=dt)          # [mg/s]
    dT_dt = savgol_filter(ts, window_length=window, polyorder=polyorder,
                          deriv=1, delta=dt)          # [°C/s]

    # dm/dT uniquement là où la température monte réellement
    heating = dT_dt > (min_rate / 60.0)
    dtg_T = np.full_like(dm_dt, np.nan)
    dtg_T[heating] = dm_dt[heating] / dT_dt[heating]  # [mg/°C]

    df = df.copy()
    df["DTG_t [mg/s]"]     = dm_dt
    df["DTG_T [mg/°C]"]    = dtg_T
    df["dTs/dt [°C/min]"]  = dT_dt * 60.0

    return df


def parse_atg(filepath: str) -> pd.DataFrame:
    """
    Parse un fichier TXT d'ATG (encodage ANSI / Windows-1252).

    Structure attendue :
        - Ligne 1 : noms des colonnes
        - Ligne 2 : unités entre crochets
        - Lignes suivantes : données en notation scientifique avec virgule décimale

    Retourne un DataFrame pandas avec les colonnes nommées et les unités
    stockées dans l'attribut df.attrs['units'].
    """

    # --- Lecture brute (encodage ANSI = cp1252 sous Windows) ---
    with open(filepath, encoding="cp1252") as f:
        raw = f.read()

    lines = raw.splitlines()

    # --- Recherche des lignes d'en-tête ---
    header_idx = None
    unit_idx = None

    for i, line in enumerate(lines):
        stripped = line.strip()
        # La ligne d'en-tête contient "Index" et "Ts"
        if re.search(r"\bIndex\b", stripped) and re.search(r"\bTs\b", stripped):
            header_idx = i
            unit_idx = i + 1
            break

    if header_idx is None:
        raise ValueError("Impossible de trouver la ligne d'en-tête dans le fichier.")

    # --- Extraction des noms de colonnes ---
    col_names = lines[header_idx].split()

    # --- Extraction des unités ---
    unit_line = lines[unit_idx].strip()
    units = re.findall(r"\[([^\]]*)\]", unit_line)
    # Associe chaque colonne à son unité (si disponible)
    units_dict = dict(zip(col_names, units))

    # Noms de colonnes enrichis avec l'unité : "Ts [°C]", "Poids [mg]", etc.
    col_names_with_units = [
        f"{col} [{units_dict[col]}]" if col in units_dict else col
        for col in col_names
    ]

    # --- Extraction des lignes de données ---
    data_lines = []
    for line in lines[unit_idx + 1:]:
        stripped = line.strip()
        if not stripped:
            continue
        # Remplace la virgule décimale européenne par un point
        normalized = stripped.replace(",", ".")
        data_lines.append(normalized)

    if not data_lines:
        raise ValueError("Aucune donnée trouvée après l'en-tête.")

    # --- Construction du DataFrame via StringIO ---
    # On utilise des noms temporaires sans espaces pour le parsing,
    # puis on renomme avec les noms enrichis "Col [unité]"
    tmp_names = [f"col_{i}" for i in range(len(col_names_with_units))]
    csv_content = "\n".join([" ".join(tmp_names)] + data_lines)
    df = pd.read_csv(
        StringIO(csv_content),
        sep=r"\s+",
        engine="python",
    )
    df.columns = col_names_with_units

    # Conversion explicite des colonnes numériques
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Suppression des lignes entièrement NaN (artefact de fin de fichier)
    df = df.dropna(how="all").reset_index(drop=True)

    return df



# ---------------------------------------------------------------------------
# Intégration des pics DTG
# ---------------------------------------------------------------------------
import numpy as np
from scipy.signal import find_peaks
from scipy.integrate import trapezoid
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def integrate_dtg_peaks(
    df: pd.DataFrame,
    prominence: float = None,
    width: int = None,
    m_init = 'auto',
    m_final = 'auto',
    manual_bounds: list[tuple] = None,
    plot: bool = True,
    plot_path: str = "dtg_integration.png",
) -> pd.DataFrame:
    """
    Détecte et intègre les pics de la courbe DTG_T [mg/°C].

    Méthode baseline : ligne droite entre les deux pieds du pic (ISO 11358).
    L'aire intégrée correspond à la perte de masse [mg] associée à chaque
    événement thermique.

    Paramètres
    ----------
    df           : DataFrame issu de parse_atg() + compute_dtg()
    prominence   : seuil de proéminence pour find_peaks (auto si None)
    width        : largeur minimale des pics en points (auto si None)
    manual_bounds: liste de tuples (T_start, T_end) en °C pour forcer les
                   bornes manuellement, ex. [(200, 350), (400, 600)]
                   Si fourni, bypasse la détection automatique.
    plot         : génère un graphique annoté
    plot_path    : chemin du fichier image de sortie

    Retourne
    --------
    DataFrame avec une ligne par pic :
        T_pic [°C], T_start [°C], T_end [°C], aire [mg], perte_masse_pct [%]
    """
    # --- Colonnes ---
    dtg_col   = next(c for c in df.columns if "DTG_T" in c)
    ts_col    = next(c for c in df.columns if c.startswith("Ts"))
    poids_col = next(c for c in df.columns if "Poids" in c)

    T    = df[ts_col].values
    dtg  = df[dtg_col].values
    if m_init=='auto' : 
        m0   = df[poids_col].iloc[0]   # masse initiale pour le % de perte
    else : 
        m0 = m_init
    if m_final=='auto' : 
        mf   = 0   # masse finale pour le % de perte
    else : 
        mf = m_final

    # --- Détection ou bornes manuelles ---
    if manual_bounds is not None:
        # Conversion des bornes en °C → indices
        peaks_info = []
        for (t_start, t_end) in manual_bounds:
            i0 = np.searchsorted(T, t_start)
            i1 = np.searchsorted(T, t_end)
            i_peak = i0 + np.argmin(dtg[i0:i1])  # min car DTG est négatif
            peaks_info.append((i_peak, i0, i1))
    else:
        # Détection automatique sur -DTG (les pertes sont des creux négatifs)
        # NaN (isotherme / refroidissement) → 0 pour la détection
        dtg_neg = -np.nan_to_num(dtg, nan=0.0)
        if prominence is None:
            prominence = 0.05 * (dtg_neg.max() - dtg_neg.min())
        if width is None:
            width = 5

        peaks, props = find_peaks(dtg_neg, prominence=prominence, width=width)

        if len(peaks) == 0:
            raise ValueError(
                "Aucun pic détecté. Essayez de réduire `prominence` ou "
                "utilisez `manual_bounds`."
            )

        # Pieds des pics fournis par find_peaks (indices flottants → entiers)
        left_bases  = props["left_bases"]
        right_bases = props["right_bases"]
        peaks_info  = list(zip(peaks, left_bases, right_bases))

    # --- Intégration pic par pic ---
    results = []
    for i_peak, i0, i1 in peaks_info:
        T_seg   = T[i0 : i1 + 1]
        dtg_seg = dtg[i0 : i1 + 1]

        # Baseline linéaire entre les deux pieds
        baseline = np.linspace(dtg_seg[0], dtg_seg[-1], len(T_seg))

        # Signal corrigé de la baseline
        dtg_corrected = dtg_seg - baseline

        # Intégration par trapèzes (unité : [mg/°C] × [°C] = [mg])
        aire = trapezoid(dtg_corrected, T_seg)

        perte_pct = abs(aire) / (m0-mf) * 100

        results.append({
            "T_pic [°C]"        : T[i_peak],
            "T_start [°C]"      : T[i0],
            "T_end [°C]"        : T[i1],
            "aire [mg]"         : aire,
            "perte_masse [%]"   : perte_pct,
        })

    df_results = pd.DataFrame(results)

    # --- Graphique annoté ---
    if plot:
        fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        # Courbe TG
        ax1 = axes[0]
        ax1.plot(T, df[poids_col].values, color="steelblue", lw=1.5, label="TG")
        ax1.set_ylabel("Masse [mg]")
        ax1.legend(loc="upper right")
        ax1.grid(True, alpha=0.3)

        # Courbe DTG + intégrations
        ax2 = axes[1]
        ax2.plot(T, dtg, color="tomato", lw=1.5, label="DTG")
        ax2.axhline(0, color="black", lw=0.5, ls="--")
        ax2.set_ylabel("DTG [mg/°C]")
        ax2.set_xlabel("Température [°C]")
        ax2.grid(True, alpha=0.3)

        colors = plt.cm.tab10.colors
        patches = []
        for k, (row, (i_peak, i0, i1)) in enumerate(
            zip(results, peaks_info)
        ):
            color = colors[k % len(colors)]
            T_seg   = T[i0 : i1 + 1]
            dtg_seg = dtg[i0 : i1 + 1]
            baseline = np.linspace(dtg_seg[0], dtg_seg[-1], len(T_seg))

            ax2.fill_between(T_seg, dtg_seg, baseline, alpha=0.35, color=color)
            ax2.axvline(T[i0],    color=color, lw=1, ls=":")
            ax2.axvline(T[i1],    color=color, lw=1, ls=":")
            ax2.axvline(T[i_peak], color=color, lw=1.2, ls="--")

            label = (
                f"Pic {k+1} : {row['T_pic [°C]']: .1f} °C\n"
                f"Δm = {abs(row['aire [mg]']):.4f} mg "
                f"({row['perte_masse [%]']:.2f} %)"
            )
            patches.append(mpatches.Patch(color=color, alpha=0.6, label=label))

            # Annotation sur TG
            ax1.axvline(T[i0],  color=color, lw=1, ls=":")
            ax1.axvline(T[i1],  color=color, lw=1, ls=":")

        ax2.legend(handles=patches, loc="lower left", fontsize=8)
        fig.suptitle("Analyse ATG — Intégration des pics DTG (baseline linéaire ISO 11358)",
                     fontsize=11)
        plt.tight_layout()
        plt.show()
        #plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        #plt.close()
        #print(f"Graphique sauvegardé : {plot_path}")

    return df_results


# ---------------------------------------------------------------------------
# Identification minéralogique par scoring
# ---------------------------------------------------------------------------

def identify_minerals(
    df_peaks: "pd.DataFrame",
    db: "pd.DataFrame",
    T_tol: float = 25.0,
    mass_loss_tol_rel: float = 0.25,
    w_temp: float = 0.5,
    w_window: float = 0.2,
    w_mass: float = 0.3,
    top_n: int = 10,
) -> "pd.DataFrame":
    """
    Identifie les minéraux probables à partir du résultat de integrate_dtg_peaks().

    Paramètres d'entrée
    -------------------
    df_peaks : DataFrame retourné par integrate_dtg_peaks(), avec colonnes :
                   T_pic [°C]      — température du pic
                   T_start [°C]    — début de la réaction mesurée
                   T_end [°C]      — fin de la réaction mesurée
                   perte_masse [%] — perte de masse intégrée (optionnelle)

    db       : DataFrame base de données minéralogique avec colonnes :
                   mineral, formula, mineral_group,
                   T_peak_C, T_start_C, T_end_C,
                   theoretical_mass_loss_pct, reaction_step, gas_released

    T_tol            : tolérance sur T_peak en °C (défaut 25°C)
    mass_loss_tol_rel: tolérance relative sur la perte de masse (défaut ±25%)
    w_temp           : poids score T_peak          (défaut 0.5)
    w_window         : poids score chevauchement   (défaut 0.2)
    w_mass           : poids score perte de masse  (défaut 0.3)
    top_n            : nombre de minéraux retournés

    Logique de scoring par step
    ---------------------------
    Un step de la DB est candidat si |T_peak_mes - T_peak_DB| <= T_tol.

    score_T      : score gaussien sur l'écart de T_peak (sigma = T_tol/2)
    score_window : chevauchement normalisé entre [T_start_mes, T_end_mes]
                   et [T_start_DB, T_end_DB]  → IoU (Intersection over Union)
    score_mass   : proximité de la perte de masse (si disponible)

    score_step = w_temp*score_T + w_window*score_window + w_mass*score_mass

    Score minéral = somme(score_steps_matchés) / n_steps_total
                    × bonus(1 + 0.15 × (n_matchés - 1))

    Probabilité = softmax(scores × 5)
    """
    import numpy as np

    # Normalisation des poids
    w_tot    = w_temp + w_window + w_mass
    w_temp   = w_temp   / w_tot
    w_window = w_window / w_tot
    w_mass   = w_mass   / w_tot

    def score_temperature(dT):
        sigma = T_tol / 2.0
        return float(np.exp(-0.5 * (dT / sigma) ** 2))

    def score_iou(a_start, a_end, b_start, b_end):
        """Intersection over Union entre deux intervalles de température."""
        inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
        union = max(a_end, b_end) - min(a_start, b_start)
        return float(inter / union) if union > 0 else 0.0

    def score_mass_loss(measured, theoretical):
        if theoretical is None or np.isnan(float(theoretical)):
            return None
        if measured is None or np.isnan(float(measured)):
            return None
        ecart_rel = abs(float(measured) - abs(float(theoretical))) / (abs(float(theoretical)) + 1e-9)
        return float(max(0.0, 1.0 - ecart_rel / mass_loss_tol_rel))

    # Convertir df_peaks en liste de dicts pour itération rapide
    peaks = []
    for _, row in df_peaks.iterrows():
        peaks.append({
            "T_pic"   : row["T_pic [°C]"],
            "T_start" : row["T_start [°C]"],
            "T_end"   : row["T_end [°C]"],
            "mass_pct": row.get("perte_masse [%]", None),
        })

    results = []

    for mineral, grp in db.groupby("mineral", sort=False):
        n_steps_total = len(grp)
        matched_steps = []
        score_accumule = 0.0

        for _, row_db in grp.iterrows():
            T_db      = row_db.get("T_peak_C",   np.nan)
            T_s_db    = row_db.get("T_start_C",  np.nan)
            T_e_db    = row_db.get("T_end_C",    np.nan)
            m_theo    = row_db.get("theoretical_mass_loss_pct", np.nan)
            step      = row_db.get("reaction_step", "?")
            gas       = row_db.get("gas_released", "")

            try:
                T_db = float(T_db)
            except (TypeError, ValueError):
                continue
            if np.isnan(T_db):
                continue

            best_score = 0.0
            best_match = None

            for pk in peaks:
                dT = abs(pk["T_pic"] - T_db)
                if dT > T_tol:
                    continue

                # Score T_peak
                s_T = score_temperature(dT)

                # Score chevauchement fenêtre [T_start, T_end]
                try:
                    s_win = score_iou(
                        pk["T_start"], pk["T_end"],
                        float(T_s_db), float(T_e_db)
                    ) if not (np.isnan(float(T_s_db)) or np.isnan(float(T_e_db))) else 0.0
                except (TypeError, ValueError):
                    s_win = 0.0

                # Score perte de masse
                s_mass = score_mass_loss(pk["mass_pct"], m_theo)

                # Score combiné — si masse absente, redistribuer son poids sur T
                if s_mass is not None:
                    s_combined = w_temp * s_T + w_window * s_win + w_mass * s_mass
                else:
                    w_t2 = w_temp + w_mass   # redistribution
                    s_combined = w_t2 * s_T + w_window * s_win

                if s_combined > best_score:
                    best_score = s_combined
                    best_match = {
                        "reaction_step"            : step,
                        "T_peak_DB [°C]"           : round(T_db, 1),
                        "T_start_DB [°C]"          : round(float(T_s_db), 1) if not np.isnan(float(T_s_db)) else "N/A",
                        "T_end_DB [°C]"            : round(float(T_e_db), 1) if not np.isnan(float(T_e_db)) else "N/A",
                        "T_peak_measured [°C]"     : round(pk["T_pic"], 1),
                        "T_start_measured [°C]"    : round(pk["T_start"], 1),
                        "T_end_measured [°C]"      : round(pk["T_end"], 1),
                        "ΔT_peak [°C]"             : round(pk["T_pic"] - T_db, 1),
                        "IoU_window"               : round(s_win, 3),
                        "theoretical_mass_loss_%"  : m_theo,
                        "measured_mass_loss_%"     : pk["mass_pct"],
                        "score_T"                  : round(s_T, 3),
                        "score_window"             : round(s_win, 3),
                        "score_mass"               : round(s_mass, 3) if s_mass is not None else "N/A",
                        "score_step"               : round(s_combined, 3),
                        "gas_released"             : gas,
                    }

            if best_match is not None:
                score_accumule += best_score
                matched_steps.append(best_match)

        # Normalisation + bonus multi-steps
        n_matched = len(matched_steps)
        score_normalise = score_accumule / n_steps_total if n_steps_total > 0 else 0.0
        if n_matched > 1:
            score_normalise *= (1.0 + 0.15 * (n_matched - 1))

        meta = grp.iloc[0]
        results.append({
            "mineral"        : mineral,
            "mineral_group"  : meta.get("mineral_group", ""),
            "formula"        : meta.get("formula", ""),
            "score_total"    : round(score_normalise, 4),
            "n_steps_matched": n_matched,
            "n_steps_total"  : n_steps_total,
            "matched_steps"  : matched_steps,
        })

    if not results:
        raise ValueError("Aucun minéral scoré — vérifiez les colonnes de db.")

    df_res = (pd.DataFrame(results)
                .sort_values("score_total", ascending=False)
                .reset_index(drop=True))

    # Softmax
    scores     = df_res["score_total"].values
    exp_scores = np.exp(scores * 5)
    df_res["probability_pct"] = (exp_scores / exp_scores.sum() * 100).round(2)

    return df_res[[
        "mineral", "mineral_group", "formula",
        "score_total", "probability_pct",
        "n_steps_matched", "n_steps_total",
        "matched_steps",
    ]].head(top_n)


def print_identification_report(df_res: "pd.DataFrame", db: "pd.DataFrame" = None) -> None:
    """
    Affiche un rapport lisible des résultats d'identification.

    Paramètres
    ----------
    df_res : DataFrame retourné par identify_minerals()
    db     : DataFrame base de données minéralogique (optionnel).
             Si fourni, affiche TOUS les steps de chaque minéral avec
             indication ✓ (matché) ou ✗ (non matché).
    """
    print("=" * 70)
    print("  IDENTIFICATION MINÉRALOGIQUE — RÉSULTATS ATG")
    print("=" * 70)

    for i, row in df_res.iterrows():
        print(f"\n#{i+1:02d}  {row['mineral']}  ({row['formula']})")
        print(f"     Groupe        : {row['mineral_group']}")
        print(f"     Score         : {row['score_total']:.4f}")
        print(f"     Probabilité   : {row['probability_pct']:.1f} %")
        print(f"     Steps matchés : {row['n_steps_matched']} / {row['n_steps_total']}")

        # Indexer les steps matchés par reaction_step pour lookup rapide
        matched_idx = {s["reaction_step"]: s for s in row["matched_steps"]}

        if db is not None:
            # Récupérer TOUS les steps du minéral dans la DB
            all_steps = db[db["mineral"] == row["mineral"]].copy()

            for _, s_db in all_steps.iterrows():
                step    = s_db.get("reaction_step", "?")
                T_s     = s_db.get("T_start_C", float("nan"))
                T_e     = s_db.get("T_end_C",   float("nan"))
                T_p     = s_db.get("T_peak_C",  float("nan"))
                m_theo  = s_db.get("theoretical_mass_loss_pct", float("nan"))
                gas     = s_db.get("gas_released", "")

                try:
                    t_range = f"[{T_s:.0f}–{T_e:.0f}°C]"
                    t_peak  = f"T_pic={T_p:.0f}°C"
                except (TypeError, ValueError):
                    t_range = "[?–?°C]"
                    t_peak  = "T_pic=?°C"

                try:
                    m_str = f"Δm_théo={float(m_theo):.2f}%"
                except (TypeError, ValueError):
                    m_str = "Δm_théo=N/A"

                if step in matched_idx:
                    s = matched_idx[step]
                    print(f"       ✓ Step {step:<6}"
                          f"  {t_range:<16} {t_peak:<14} {m_str:<18}"
                          f"  → T_mes={s['T_peak_measured [°C]']}°C"
                          f"  ΔT={s['ΔT_peak [°C]']:+.1f}°C"
                          f"  IoU={s['IoU_window']:.2f}"
                          f"  score={s['score_step']:.3f}"
                          f"  gaz={gas}")
                else:
                    print(f"       ✗ Step {step:<6}"
                          f"  {t_range:<16} {t_peak:<14} {m_str:<18}"
                          f"  → non détecté"
                          f"  gaz={gas}")
        else:
            # Comportement sans DB : uniquement les steps matchés
            for s in row["matched_steps"]:
                print(f"       ✓ Step {s['reaction_step']:<6}"
                      f"  T_DB=[{s['T_start_DB [°C]']}–{s['T_end_DB [°C]']}°C]"
                      f"  T_mes=[{s['T_start_measured [°C]']}–{s['T_end_measured [°C]']}°C]"
                      f"  ΔT={s['ΔT_peak [°C]']:+.1f}°C"
                      f"  IoU={s['IoU_window']:.2f}"
                      f"  score={s['score_step']:.3f}"
                      f"  gaz={s['gas_released']}")

    print("\n" + "=" * 70)


def list_minerals(
    db: "pd.DataFrame",
    group: str = None,
    search: str = None,
) -> "pd.DataFrame":
    """
    Liste les minéraux disponibles dans la base de données thermique (TDB).

    Paramètres
    ----------
    db     : DataFrame base de données minéralogique
    group  : filtre sur mineral_group (ex. "Carbonates") — insensible à la casse
    search : recherche libre sur le nom ou la formule (ex. "Ca", "ankeri")

    Retourne
    --------
    DataFrame avec une ligne par minéral (dédupliqué) :
        mineral, formula, mineral_group, n_steps,
        T_range [°C]  (min T_start → max T_end de tous ses steps)

    Exemples
    --------
    list_minerals(db)                          # tous les minéraux
    list_minerals(db, group="Carbonates")      # filtrer par groupe
    list_minerals(db, search="Ca")             # recherche dans nom + formule
    list_minerals(db, group="Oxides", search="Fe")
    """
    df = db.copy()

    # Filtre groupe
    if group is not None:
        mask = df["mineral_group"].str.contains(group, case=False, na=False)
        df = df[mask]

    # Filtre recherche libre (nom + formule)
    if search is not None:
        mask = (
            df["mineral"].str.contains(search, case=False, na=False) |
            df["formula"].str.contains(search, case=False, na=False)
        )
        df = df[mask]

    if df.empty:
        print("Aucun minéral trouvé avec ces critères.")
        return pd.DataFrame()

    # Agrégation par minéral
    summary = (
        df.groupby("mineral", sort=True)
        .agg(
            formula       = ("formula",       "first"),
            mineral_group = ("mineral_group", "first"),
            n_steps       = ("reaction_step", "count"),
            T_min         = ("T_start_C",     "min"),
            T_max         = ("T_end_C",       "max"),
        )
        .reset_index()
    )

    summary["T_range [°C]"] = (
        summary["T_min"].round(0).astype(int).astype(str)
        + " – "
        + summary["T_max"].round(0).astype(int).astype(str)
    )
    summary = summary.drop(columns=["T_min", "T_max"])

    return summary[["mineral", "formula", "mineral_group", "n_steps", "T_range [°C]"]]


def print_minerals(db: "pd.DataFrame", group: str = None, search: str = None) -> None:
    """
    Affiche la liste des minéraux de la TDB de façon lisible.

    Exemples
    --------
    print_minerals(db)
    print_minerals(db, group="Sulfates")
    print_minerals(db, search="Fe")
    """
    df = list_minerals(db, group=group, search=search)
    if df.empty:
        return

    # En-tête
    n_minerals = len(df)
    n_groups   = df["mineral_group"].nunique()
    title = "Minéraux disponibles dans la TDB"
    if group:
        title += f" — groupe : {group}"
    if search:
        title += f" — recherche : '{search}'"

    print("=" * 70)
    print(f"  {title}")
    print(f"  {n_minerals} minéral(aux)  |  {n_groups} groupe(s)")
    print("=" * 70)

    current_group = None
    for _, row in df.sort_values(["mineral_group", "mineral"]).iterrows():
        if row["mineral_group"] != current_group:
            current_group = row["mineral_group"]
            print(f"\n  ▸ {current_group}")
        steps_str = f"{row['n_steps']} step{'s' if row['n_steps'] > 1 else ' '}"
        print(f"      {row['mineral']:<25}  {row['formula']:<30}  "
              f"{steps_str:<9}  {row['T_range [°C]']} °C")

    print("\n" + "=" * 70)


# ---------------------------------------------------------------------------
# Travail sur un DataFrame « long » : plusieurs essais, colonne ID
# ---------------------------------------------------------------------------
M_CACO3 = 100.09   # g/mol
M_CO2   = 44.01    # g/mol

# Palette catégorielle (ordre fixe : une couleur suit toujours le même ID/groupe)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def _cols(df):
    """Noms des colonnes T, masse, DTG_T (robuste aux variantes)."""
    ts    = next(c for c in df.columns if c.startswith("Ts"))
    poids = next(c for c in df.columns if c.startswith("Poids") and "ini" not in c)
    dtg   = next(c for c in df.columns if "DTG_T" in c)
    return ts, poids, dtg


def _heating(sub, ts, poids, dtg):
    """Partie en chauffe d'un essai (DTG_T défini, T strictement croissante)."""
    sub = sub[sub[dtg].notna()]
    T = sub[ts].values
    keep = np.concatenate([[True], np.diff(T) > 0])
    return sub[keep]


def reference_mass(sub, ref="T_ref", T_ref=105.0):
    """
    Masse de référence d'un essai (un seul ID).

    ref = "T_ref"   : masse lue sur la TG à T_ref (masse sèche, défaut 105 °C)
          "initial" : premier point de la TG
          "final"   : dernier point de la TG (masse calcinée)
          un nom de colonne (ex. "Poids ini [mg]") : valeur de cette colonne
    """
    ts, poids, dtg = _cols(sub)
    if ref == "T_ref":
        h = _heating(sub, ts, poids, dtg)
        return float(np.interp(T_ref, h[ts].values, h[poids].values))
    if ref == "initial":
        return float(sub[poids].iloc[0])
    if ref == "final":
        return float(sub[poids].iloc[-1])
    if ref in sub.columns:
        return float(sub[ref].iloc[0])
    raise ValueError(f"`ref` inconnu : {ref!r}")


def carbonate_content(
    df_atg: pd.DataFrame,
    bounds: tuple = (400, 760),
    ref: str = "T_ref",
    T_ref: float = 105.0,
    groups: dict = None,
    ids: list = None,
    id_col: str = "ID",
):
    """
    Teneur en carbonates de chaque essai d'un DataFrame long.

    df_atg : concaténation de DataFrames parse_atg() + compute_dtg(),
             avec une colonne `id_col` qui identifie l'essai.
    bounds : bornes d'intégration DTG [°C] (baseline linéaire)
    ref    : masse de référence (voir reference_mass) :
             "T_ref" (défaut, masse sèche à T_ref), "initial", "final",
             ou un nom de colonne, ex. "Poids ini [mg]"
    groups : optionnel, {"nom": [IDs]} pour moyenne ± écart-type par groupe,
             ex. {"Carbonaté": [1, 2, 3]}
    ids    : optionnel, liste des ID à traiter (défaut : tous)

    Retourne
    --------
    res     : une ligne par ID
              m_ref [mg], CO2 [mg], CO2 [%], CaCO3 [%]
    summary : (si groups) moyenne, écart-type et n par groupe
    """
    if ids is None:
        ids = list(pd.unique(df_atg[id_col]))

    rows = []
    for i in ids:
        sub = df_atg[df_atg[id_col] == i].reset_index(drop=True)
        m_ref = reference_mass(sub, ref, T_ref)
        r = integrate_dtg_peaks(sub, manual_bounds=[bounds],
                                m_init=m_ref, m_final=0, plot=False)
        co2 = abs(float(r["aire [mg]"].iloc[0]))
        rows.append({
            id_col       : i,
            "m_ref [mg]" : m_ref,
            "CO2 [mg]"   : co2,
            "CO2 [%]"    : co2 / m_ref * 100,
            "CaCO3 [%]"  : co2 / m_ref * 100 * M_CACO3 / M_CO2,
        })
    res = pd.DataFrame(rows)
    res.attrs.update(bounds=bounds, ref=ref, T_ref=T_ref)

    if groups is None:
        return res

    summ = []
    for name, g_ids in groups.items():
        v = res.loc[res[id_col].isin(g_ids), ["CO2 [%]", "CaCO3 [%]"]]
        summ.append({
            "groupe"            : name,
            "n"                 : len(v),
            "CO2 moyen [%]"     : v["CO2 [%]"].mean(),
            "CO2 σ [%]"         : v["CO2 [%]"].std(ddof=1),
            "CaCO3 moyen [%]"   : v["CaCO3 [%]"].mean(),
            "CaCO3 σ [%]"       : v["CaCO3 [%]"].std(ddof=1),
        })
    return res, pd.DataFrame(summ)


def plot_atg(
    df_atg: pd.DataFrame,
    ids: list = None,
    groups: dict = None,
    names: dict = None,
    ref: str = "T_ref",
    T_ref: float = 105.0,
    bounds: tuple = None,
    show_individual: bool = True,
    T_step: float = 0.5,
    id_col: str = "ID",
    plot_path: str = None,
):
    """
    Trace TG (haut) et DTG (bas) avec plotly à partir d'un DataFrame long.

    Deux modes :
      - groups=None : une courbe par ID (couleur fixe par ID)
      - groups={"Carbonaté": [1, 2, 3], "Blanc": [0]} : une courbe moyenne
        ± 1 écart-type par groupe (réplicats en trait fin si
        show_individual=True). Un groupe d'un seul ID = sa courbe.

    Normalisation :
      ref = None : masses brutes [mg] et DTG [mg/°C]
      sinon      : % de la masse de référence (voir reference_mass) et
                   DTG en %/°C. Indispensable pour comparer des essais
                   de masses différentes.

    names  : optionnel, {ID: "nom affiché"} (défaut : "ID 1", ...)
    bounds : optionnel, (T_start, T_end) : grise la fenêtre d'intégration
    T_step : pas de la grille commune pour les moyennes de groupe [°C]
    plot_path : .html (interactif, autonome) ou .png/.svg/.pdf (kaleido)
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if ids is None:
        ids = list(pd.unique(df_atg[id_col]))
    if names is None:
        names = {}
    ts, poids, dtg = _cols(df_atg)
    ink, ink2, c_win = "#191919", "#666666", "#ececec"

    # --- Courbes normalisées par ID (partie en chauffe) ---
    curves = {}
    for i in ids:
        sub = df_atg[df_atg[id_col] == i].reset_index(drop=True)
        h = _heating(sub, ts, poids, dtg)
        k = 1.0 if ref is None else 100.0 / reference_mass(sub, ref, T_ref)
        curves[i] = (h[ts].values, h[poids].values * k, h[dtg].values * k)

    if ref is None:
        y_tg, y_dtg, u_tg, u_dtg = "Masse [mg]", "DTG [mg/°C]", " mg", " mg/°C"
    else:
        lab_ref = {"T_ref": f"m({T_ref:.0f} °C)", "initial": "m initiale",
                   "final": "m finale"}.get(ref, ref)
        y_tg  = f"Masse [% de {lab_ref}]"
        y_dtg = "DTG [%/°C]"
        u_tg, u_dtg = " %", " %/°C"

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06)

    def rgba(hex_, a):
        h = hex_.lstrip("#")
        return f"rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{a})"

    def add_line(x, y, row, name, color, width, group, show, fmt, u, dash=None):
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", name=name, legendgroup=group,
            showlegend=show, line=dict(color=color, width=width, dash=dash),
            hovertemplate=f"{name} : %{{y:{fmt}}}{u}<extra></extra>",
        ), row=row, col=1)

    panels = [(1, 1, ".2f", u_tg), (2, 2, ".4f", u_dtg)]   # (row, index courbe)

    if groups is None:
        for n_, i in enumerate(ids):
            name, color = names.get(i, f"ID {i}"), PALETTE[n_ % len(PALETTE)]
            T, *Y = curves[i]
            for row, j, fmt, u in panels:
                add_line(T, Y[j - 1], row, name, color, 2, f"id{i}",
                         row == 1, fmt, u)
    else:
        for n_, (gname, g_ids) in enumerate(groups.items()):
            color = PALETTE[n_ % len(PALETTE)]
            g_ids = [i for i in g_ids if i in curves]
            lo = max(curves[i][0].min() for i in g_ids)
            hi = min(curves[i][0].max() for i in g_ids)
            grid = np.arange(np.ceil(lo), np.floor(hi) + T_step / 2, T_step)
            ng = len(g_ids)
            for row, j, fmt, u in panels:
                Y = np.array([np.interp(grid, curves[i][0], curves[i][j])
                              for i in g_ids])
                mu = Y.mean(0)
                if ng > 1 and show_individual:
                    for i, y in zip(g_ids, Y):
                        add_line(grid, y, row, names.get(i, f"ID {i}"),
                                 rgba(color, 0.45), 0.8, f"{gname}_ind",
                                 False, fmt, u)
                if ng > 1:
                    sd = Y.std(0, ddof=1)
                    fig.add_trace(go.Scatter(
                        x=np.concatenate([grid, grid[::-1]]),
                        y=np.concatenate([mu + sd, (mu - sd)[::-1]]),
                        fill="toself", fillcolor=rgba(color, 0.2),
                        line=dict(width=0), hoverinfo="skip",
                        legendgroup=gname, showlegend=False,
                    ), row=row, col=1)
                    fig.add_trace(go.Scatter(
                        x=grid, y=mu, mode="lines", customdata=sd,
                        name=f"{gname} (n = {ng}, ± 1σ)", legendgroup=gname,
                        showlegend=row == 1, line=dict(color=color, width=2.5),
                        hovertemplate=(f"{gname} : %{{y:{fmt}}} ± "
                                       f"%{{customdata:{fmt}}}{u}<extra></extra>"),
                    ), row=row, col=1)
                else:
                    add_line(grid, mu, row, gname, color, 2.5, gname,
                             row == 1, fmt, u)

    if bounds is not None:
        for row in (1, 2):
            fig.add_vrect(x0=bounds[0], x1=bounds[1], fillcolor=c_win,
                          opacity=1, layer="below", line_width=0,
                          row=row, col=1)

    axis = dict(showgrid=True, gridcolor="#e3e3e3", zeroline=False,
                showline=True, linecolor="#bdbdbd", ticks="outside",
                tickcolor="#bdbdbd", tickfont=dict(color=ink2),
                title_font=dict(color=ink))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    fig.update_yaxes(title_text=y_tg, row=1, col=1)
    fig.update_yaxes(title_text=y_dtg, row=2, col=1)
    fig.update_xaxes(title_text="Température [°C]", row=2, col=1)
    fig.update_xaxes(showspikes=True, spikemode="across", spikethickness=1,
                     spikecolor="#9a9a9a", spikedash="solid")
    fig.update_layout(
        template="simple_white", width=900, height=750,
        font=dict(family="Arial", size=13, color=ink),
        hovermode="x unified", plot_bgcolor="white",
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom",
                    groupclick="togglegroup"),
        margin=dict(l=80, r=30, t=90, b=60),
    )
    try:   # titre d'infobulle « T = … °C » (plotly >= 6.3)
        fig.update_xaxes(unifiedhovertitle=dict(text="T = %{x:.1f} °C"))
    except ValueError:
        fig.update_xaxes(hoverformat=".1f")

    if plot_path:
        if plot_path.lower().endswith(".html"):
            fig.write_html(plot_path, include_plotlyjs=True)
        else:
            fig.write_image(plot_path, scale=3)   # nécessite kaleido
    return fig
