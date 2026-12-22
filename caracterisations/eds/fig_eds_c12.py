"""Figure EDS du cube C12 : cartes Ca/Si et distributions matrice / agglomérats.

Utilisation dans le notebook (fichier placé à côté du .ipynb) :

    import pandas as pd
    from fig_eds_c12 import figure_eds, tableau_eds

    df_C12 = pd.read_parquet("data/C12_eds_intensites_nettes.parquet")
    fig = figure_eds(df_C12)
    fig.savefig("figures/Fig_EDS_C12.png", dpi=300)
    tableau_eds(df_C12)

Dépendances : numpy, pandas, scipy, matplotlib.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

CA, SI, PIX = "Ca_Ka", "Si_Ka", "pixsize (µm)"

# zone du dataframe : (nom affiché, couleur, style de trait), dans l'ordre voulu
ZONES = {
    "center":  ("Core", "#4d4d4d", "-"),
    "bottom":  ("Mould base", "#1f5fa8", "--"),
    "top":     ("Casting face, 4 mm", "#d1495b", "-"),
    "top_deg": ("Casting face, 1 mm", "#8c1c2b", ":"),
}

STYLE = {
    "font.family": "sans-serif", "font.size": 9,
    "axes.titlesize": 9, "axes.labelsize": 9, "axes.titlelocation": "left",
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "legend.frameon": False,
    "pdf.fonttype": 42, "svg.fonttype": "none",
}


def cartes(df, zone):
    """Cartes 2D (Ca, Si) d'une zone."""
    d = df[df["zone"] == zone]
    if d.empty:
        raise ValueError(f"Zone absente du dataframe : {zone!r}")
    return [d.pivot(index="row", columns="column", values=e).to_numpy(float)
            for e in (CA, SI)]


def rapport(ca, si):
    """Ca/Si par pixel ; NaN si l'intensité nette de Si est nulle ou négative."""
    return np.divide(ca, si, out=np.full_like(ca, np.nan), where=si > 0)


def masque_agglomerats(ca, si, seuil=0.5, sigma=1, taille_min=50):
    """True dans les agglomérats de fumée de silice.

    Ca et Si sont lissés (gaussienne, sigma en pixels), puis seuillés sur Ca/Si.
    Les trous sont comblés et les objets de moins de `taille_min` pixels écartés.
    """
    lisse = rapport(ndi.gaussian_filter(ca, sigma), ndi.gaussian_filter(si, sigma))
    etiquettes, _ = ndi.label(ndi.binary_fill_holes(lisse < seuil))
    garder = np.bincount(etiquettes.ravel()) >= taille_min
    garder[0] = False
    return garder[etiquettes]


def ic_blocs(ca, si, masque, bloc=32, n=3000, graine=0):
    """Intervalle à 95 % de ΣCa/ΣSi par bootstrap de blocs.

    Il ne décrit que la variabilité à l'intérieur du champ, pas entre champs.
    """
    ny, nx = ca.shape
    sommes = np.array([
        [np.where(masque, im, 0)[i:i + bloc, j:j + bloc].sum() for im in (ca, si)]
        for i in range(0, ny, bloc) for j in range(0, nx, bloc)
    ])
    tirages = np.random.default_rng(graine).integers(0, len(sommes), (n, len(sommes)))
    t = sommes[tirages].sum(axis=1)
    return np.percentile(t[:, 0] / t[:, 1], [2.5, 97.5])


def tableau_eds(df, zones=ZONES, **segmentation):
    """ΣCa/ΣSi, intervalle à 95 % et médiane, par zone et par phase."""
    lignes = []
    for zone, (nom, *_) in zones.items():
        ca, si = cartes(df, zone)
        agg = masque_agglomerats(ca, si, **segmentation)
        for phase, m in (("Matrix", ~agg), ("Agglomerates", agg)):
            bas, haut = ic_blocs(ca, si, m)
            lignes.append({
                "Zone": nom, "Phase": phase, "Area (%)": 100 * m.mean(),
                "ΣCa/ΣSi": ca[m].sum() / si[m].sum(),
                "CI95 low": bas, "CI95 high": haut,
                "Median": np.nanmedian(rapport(ca, si)[m]),
            })
    return pd.DataFrame(lignes).set_index(["Phase", "Zone"]).sort_index(
        level=0, sort_remaining=False).round(3)


def figure_eds(df, zones=ZONES, vmax=3, echelle_um=100, largeur=7.2, hauteur=4.5,
               classes_matrice=np.linspace(0, 4, 41),
               classes_agg=np.linspace(0, 0.8, 41), **segmentation):
    """(a) cartes Ca/Si, (b) distribution matrice, (c) distribution agglomérats.

    Chaque distribution est normalisée par le nombre de pixels de la phase.
    `segmentation` : seuil, sigma, taille_min (voir masque_agglomerats).
    """
    donnees = {}
    for zone in zones:
        ca, si = cartes(df, zone)
        donnees[zone] = rapport(ca, si), masque_agglomerats(ca, si, **segmentation)
    pix = float(df[PIX].iloc[0])
    lettre = dict(fontweight="bold", fontsize=10, va="bottom", ha="right")

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(largeur, hauteur))
        haut = fig.add_gridspec(1, len(zones), left=0.075, right=0.91,
                                top=0.94, bottom=0.60, wspace=0.06)
        bas = fig.add_gridspec(1, 2, left=0.075, right=0.91,
                               top=0.49, bottom=0.11, wspace=0.16)

        # (a) cartes
        axes = []
        for i, (zone, (nom, *_)) in enumerate(zones.items()):
            r, agg = donnees[zone]
            ax = fig.add_subplot(haut[i])
            image = ax.imshow(r, vmin=0, vmax=vmax, cmap="viridis",
                              interpolation="nearest")
            if agg.any():
                ax.contour(agg, [0.5], colors="white", linewidths=0.7)
            ax.set(xticks=[], yticks=[], title=nom)
            ny, nx = r.shape
            x1, long = 0.96 * nx, echelle_um / pix
            ax.plot([x1 - long, x1], [0.94 * ny] * 2, color="white", lw=2.5,
                    solid_capstyle="butt")
            if i == 0:
                ax.text(x1 - long / 2, 0.885 * ny, f"{echelle_um} µm", color="white",
                        ha="center", va="bottom", fontsize=7,
                        bbox=dict(facecolor="black", edgecolor="none", alpha=0.75, pad=1.2))
            axes.append(ax)
        axes[0].text(-0.05, 1.03, "a", transform=axes[0].transAxes, **lettre)
        fig.canvas.draw()
        p = axes[-1].get_position()
        cax = fig.add_axes([0.92, p.y0, 0.012, p.height])
        fig.colorbar(image, cax=cax, extend="max", label="Ca Kα / Si Kα")

        # (b) et (c) distributions
        for i, (titre, classes) in enumerate((("Matrix", classes_matrice),
                                              ("Silica fume agglomerates", classes_agg))):
            ax = fig.add_subplot(bas[i])
            for zone, (nom, couleur, trait) in zones.items():
                r, agg = donnees[zone]
                v = r[agg if i else ~agg]
                v = v[np.isfinite(v)]
                h = 100 * np.histogram(v, classes)[0] / max(v.size, 1)
                ax.stairs(h, classes, color=couleur, ls=trait, lw=1.5, label=nom)
            ax.set(xlim=(classes[0], classes[-1]), title=titre,
                   xlabel="Ca Kα / Si Kα net intensity ratio")
            ax.set_ylim(0, ax.get_ylim()[1])
            if i == 0:
                ax.set_ylabel("Pixels of the phase (%)")
                ax.legend(loc="upper right")
            ax.text(-0.05, 1.03, "bc"[i], transform=ax.transAxes, **lettre)
    return fig


if __name__ == "__main__":
    from pathlib import Path
    ici = Path(__file__).parent
    donnees_c12 = pd.read_parquet(ici / "data/C12_eds_intensites_nettes.parquet")
    print(tableau_eds(donnees_c12).to_string())
    figure_eds(donnees_c12).savefig(ici / "figures/Fig_EDS_C12.png", dpi=300)
