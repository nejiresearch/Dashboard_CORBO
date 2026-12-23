from __future__ import annotations

import io
import math
from pathlib import Path

import ipywidgets as W
import k3d
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display
from PIL import Image

import os
import re
import shutil

import numpy as np
import tifffile
import zarr
from tqdm import tqdm
from zarr.storage import ZipStore

TIFF_EXT = (".tif", ".tiff")


def path_size(path: str) -> int:
    """Taille en octets d'un fichier ou d'un dossier (récursif)."""
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(root, f))
               for root, _, files in os.walk(path) for f in files)


def human(n: float) -> str:
    for unit in ("o", "Ko", "Mo", "Go", "To"):
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} Po"


def natural_key(name: str):
    """Tri naturel : slice_2 avant slice_10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def list_tiff_files(folder: str) -> list:
    """Liste triée (ordre naturel) des .tif/.tiff d'un dossier, fichiers cachés exclus."""
    files = [f for f in os.listdir(folder)
             if f.lower().endswith(TIFF_EXT) and not f.startswith(".")]
    if not files:
        raise FileNotFoundError(f"Aucun fichier .tif/.tiff dans : {folder}")
    return [os.path.join(folder, f) for f in sorted(files, key=natural_key)]


def convert_tiff_to_zarr(input_path: str, output_path: str,
                         chunks: tuple = (128, 256, 256),
                         as_zip: bool = False,
                         overwrite: bool = False) -> str:
    """
    Convertit en Zarr (Zarr 3) :
      - un TIFF 3D (input_path = fichier), ou
      - un stack d'images TIFF 2D (input_path = dossier, une image = une tranche,
        ordre naturel des noms de fichiers).

    as_zip=False    -> dossier .zarr (modifiable, écriture parallèle possible)
    as_zip=True     -> fichier unique .zarr.zip (lecture seule conseillée)
    overwrite=False -> erreur si la sortie existe déjà (par défaut)
    overwrite=True  -> remplace la sortie existante

    Retourne le chemin de sortie effectif.
    """
    if as_zip and not output_path.endswith(".zip"):
        output_path += ".zip"

    # --- Sécurités (avant toute lecture/écriture) ---
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Entrée introuvable : {input_path}")

    is_stack = os.path.isdir(input_path)

    real_in = os.path.realpath(input_path)
    real_out = os.path.realpath(output_path)
    if real_out == real_in:
        raise ValueError("La sortie ne peut pas être l'entrée.")
    if is_stack and real_in.startswith(real_out + os.sep):
        raise ValueError("Le dossier d'entrée est à l'intérieur de la sortie : "
                         "overwrite le supprimerait.")

    files = list_tiff_files(input_path) if is_stack else None

    if os.path.exists(output_path):
        if not overwrite:
            raise FileExistsError(
                f"{output_path} existe déjà. Utilise overwrite=True pour le remplacer.")
        print(f"⚠ {output_path} existe déjà et va être remplacé.")
        if os.path.isdir(output_path):
            shutil.rmtree(output_path)
        else:
            os.remove(output_path)

    # --- Forme et type des données ---
    if is_stack:
        with tifffile.TiffFile(files[0]) as tif:
            page_shape, dtype = tif.series[0].shape, tif.series[0].dtype
        if len(page_shape) != 2:
            raise ValueError(f"Images 2D attendues, {files[0]} a la forme {page_shape}")
        shape = (len(files),) + tuple(page_shape)
        print(f"Stack de {len(files)} images : {os.path.basename(files[0])} "
              f"... {os.path.basename(files[-1])}")
    else:
        data = tifffile.imread(input_path)
        shape, dtype = data.shape, data.dtype
    print(f"Shape: {shape}, dtype: {dtype}")

    # --- Conversion ---
    store = ZipStore(output_path, mode="w") if as_zip else output_path
    try:
        z = zarr.create_array(store=store, shape=shape, chunks=chunks, dtype=dtype)
        if is_stack:
            # Écriture par blocs de chunks[0] tranches : chaque chunk est écrit une seule fois
            depth = chunks[0]
            for z0 in tqdm(range(0, len(files), depth), desc="Blocs"):
                block_files = files[z0:z0 + depth]
                block = np.empty((len(block_files),) + shape[1:], dtype=dtype)
                for k, f in enumerate(block_files):
                    img = tifffile.imread(f)
                    if img.shape != shape[1:] or img.dtype != dtype:
                        raise ValueError(
                            f"{os.path.basename(f)} : forme {img.shape} / {img.dtype}, "
                            f"attendu {shape[1:]} / {dtype}")
                    block[k] = img
                z[z0:z0 + len(block_files)] = block
        else:
            z[:] = data
    except BaseException:
        if as_zip:
            store.close()
        # Pas de sortie à moitié écrite
        if os.path.isdir(output_path):
            shutil.rmtree(output_path)
        elif os.path.exists(output_path):
            os.remove(output_path)
        raise
    else:
        if as_zip:
            store.close()  # indispensable pour finaliser le zip

    # --- Bilan des tailles ---
    size_in = sum(map(os.path.getsize, files)) if is_stack else path_size(input_path)
    size_out = path_size(output_path)
    print(f"TIFF : {human(size_in)}  ({'stack de ' + str(len(files)) + ' fichiers' if is_stack else 'fichier 3D'})")
    print(f"Zarr : {human(size_out)}  ({'zip' if as_zip else 'dossier'})")
    print(f"Ratio : {size_out / size_in:.1%} de la taille initiale "
          f"(compression x{size_in / size_out:.2f})")
    print(f"Conversion terminée -> {output_path}")
    return output_path


def open_zarr_readonly(path: str):
    """Ouvre un .zarr (dossier) ou .zarr.zip en lecture seule.
    Retourne (array, store). Pour un zip, appeler store.close() à la fin."""
    store = ZipStore(path, mode="r") if path.endswith(".zip") else path
    return zarr.open_array(store=store, mode="r"), store



import hashlib
import json
import shutil
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import zarr  # zarr >= 3


def _sha256(path: Path, bufsize: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def prepare_working_data(
    zip_path: str,
    working_dir: str,
    overwrite: bool = False,
    central_log_path: str | None = None,
    compute_hash: bool = True,
) -> Path:
    """Décompresse une archive .zarr.zip vers un dossier .zarr de travail.

    L'extraction se fait dans un dossier temporaire puis est renommée :
    un dossier de travail existant est donc toujours complet.
    Les métadonnées (attributs, compression, fill_value...) sont conservées
    telles quelles, et la provenance est écrite dans provenance.json.
    """
    zip_p = Path(zip_path).resolve()
    work_p = Path(working_dir).resolve()

    if not zip_p.is_file():
        raise FileNotFoundError(f"Source introuvable : {zip_p}")
    if work_p.suffix != ".zarr":
        # Garde-fou : on ne fera jamais rmtree sur un dossier quelconque.
        raise ValueError(f"working_dir doit se terminer par .zarr : {work_p}")

    prov_file = work_p / "provenance.json"

    if work_p.exists() and not overwrite:
        if not prov_file.exists():
            raise RuntimeError(
                f"{work_p} existe mais n'a pas de provenance.json "
                "(extraction incomplète ou dossier étranger). Relancer avec overwrite=True."
            )
        prov = json.loads(prov_file.read_text(encoding="utf-8"))
        if prov.get("source") != str(zip_p):
            print(f"⚠️ Le dossier de travail vient d'une autre source : {prov.get('source')}")
        print(f"📂 Utilisation de l'espace de travail existant : {work_p}")
        return work_p

    work_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = Path(tempfile.mkdtemp(dir=work_p.parent, prefix=f".{work_p.name}.tmp-"))
    try:
        print(f"🚀 Extraction de {zip_p.name} vers {work_p}")
        with zipfile.ZipFile(zip_p) as zf:
            zf.extractall(tmp_p)

        zarr.open(store=str(tmp_p), mode="r")  # vérifie que le résultat est un zarr lisible

        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        prov = {
            "extracted_at": timestamp,
            "source": str(zip_p),
            "source_size": zip_p.stat().st_size,
            "source_sha256": _sha256(zip_p) if compute_hash else None,
            "zarr_version": zarr.__version__,
        }
        (tmp_p / "provenance.json").write_text(
            json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        if work_p.exists():
            print(f"⚠️ Écrasement de l'espace de travail : {work_p}")
            shutil.rmtree(work_p)
        tmp_p.rename(work_p)
    except BaseException:
        shutil.rmtree(tmp_p, ignore_errors=True)
        raise

    if central_log_path:
        log_p = Path(central_log_path)
        log_p.parent.mkdir(parents=True, exist_ok=True)
        with open(log_p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "extraction", "target": str(work_p), **prov}) + "\n")

    print(f"✅ Espace de travail prêt : {work_p}")
    return work_p


"""Viewer 3D interactif pour notebook Jupyter, dans l'esprit d'itkwidgets.

    from viewer3d import view
    v = view("data_working/cyl_1.zarr")          # chemin zarr (array ou groupe)
    v = view(mon_array_numpy, spacing=(1, 0.5, 0.5))  # ou un tableau (z, y, x)
    v = view("data_working/cyl_1.zarr", full_res_2d=True)  # coupes 2D pleine résolution
    v                                            # (dernière ligne de la cellule)

    v.save_html("resultat")   # -> resultat.html (autonome, fonctionne hors ligne)
    v.save_png("resultat")    # -> resultat_coupes.png + resultat_3d.png

Dépendances : pip install k3d plotly ipywidgets matplotlib zarr numpy pillow
Tout fonctionne hors ligne (k3d et plotly embarquent leur JavaScript).
"""

import base64
import html
import math
import threading
from datetime import datetime
from pathlib import Path

import ipywidgets as W
import k3d
import matplotlib
import numpy as np
import plotly.graph_objects as go
from PIL import Image, ImageDraw
from plotly.subplots import make_subplots

COLORMAPS = {  # nom affiché -> palette matplotlib
    "Gris": "gray", "Os": "bone", "Viridis": "viridis", "Inferno": "inferno",
    "Magma": "magma", "Plasma": "plasma", "Jet": "jet", "Coolwarm": "coolwarm",
}
DIM = "rgba(0,0,0,0.65)"  # voile sur la zone découpée
CROSS = "gold"
AXES = "zyx"  # axe 0 = z, 1 = y, 2 = x
VIEWS = ("z", "y", "x")  # ordre des vues 2D
# vue (clé = axe normal au plan) -> (axe des lignes, axe des colonnes)
ROWS_COLS = {"z": (1, 2), "y": (0, 2), "x": (0, 1)}
TITLES = {"z": "Axiale", "y": "Coronale", "x": "Sagittale"}


def _mpl_cmap(name: str, reverse: bool = False):
    cm = matplotlib.colormaps[COLORMAPS[name]]
    return cm.reversed() if reverse else cm


def _k3d_cmap(name: str, reverse: bool = False) -> np.ndarray:
    """Palette au format k3d : [t, r, g, b, t, r, g, b, ...] avec t, r, g, b dans [0, 1]."""
    t = np.linspace(0, 1, 256)
    rgb = _mpl_cmap(name, reverse)(t)[:, :3]
    return np.column_stack([t, rgb]).ravel().astype(np.float32)


def _plotly_colorscale(name: str, reverse: bool = False, n: int = 32):
    cm = _mpl_cmap(name, reverse)
    return [[i / (n - 1), "rgb({},{},{})".format(*(int(255 * c) for c in cm(i / (n - 1))[:3]))]
            for i in range(n)]


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
def _open_source(source, max_size: int):
    """Renvoie (tableau pleine résolution, tableau à utiliser pour la 3D réduite).

    - chemin -> ouvert avec zarr
    - groupe zarr (multi-échelle) -> niveau le plus fin + niveau le plus fin <= max_size
    - tableau (numpy / zarr.Array) -> le même tableau pour les deux
    """
    if isinstance(source, (str, Path)):
        import zarr

        source = zarr.open(store=str(source), mode="r")
    try:
        import zarr

        if isinstance(source, zarr.Group):
            arrays = sorted((a for _, a in source.arrays() if a.ndim == 3),
                            key=lambda a: -math.prod(a.shape))
            if not arrays:
                raise ValueError("Aucun tableau 3D trouvé dans le groupe zarr.")
            coarse = next((a for a in arrays if max(a.shape) <= max_size), arrays[-1])
            return arrays[0], coarse
    except ImportError:
        pass
    if source.ndim != 3:
        raise ValueError(f"Volume 3D attendu, reçu ndim={source.ndim} (shape={source.shape}).")
    return source, source


def _as_float(a) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if not np.isfinite(a).all():
        a = np.nan_to_num(a, nan=float(np.nanmin(a)) if np.isfinite(a).any() else 0.0)
    return a


def load_volume(source, max_size: int = 256) -> tuple[np.ndarray, int]:
    """Charge un volume (z, y, x) en float32, sous-échantillonné à max_size voxels par axe."""
    _, coarse = _open_source(source, max_size)
    step = max(1, math.ceil(max(coarse.shape) / max_size))
    return np.ascontiguousarray(_as_float(coarse[::step, ::step, ::step])), step


# --------------------------------------------------------------------------- #
# Viewer
# --------------------------------------------------------------------------- #
class Viewer:
    """Rendu 3D (volume / MIP) + plans de coupe + découpe + 3 vues 2D plotly + export.

    Les curseurs de coupe et de découpe sont exprimés en indices du volume affiché
    en 2D : pleine résolution si full_res_2d=True, volume réduit sinon.
    """

    def __init__(self, source, spacing=(1.0, 1.0, 1.0), max_size: int = 256,
                 cmap: str = "Gris", height: int = 600, name: str | None = None,
                 full_res_2d: bool = False, max_px_2d: int = 1024, height_2d: int = 420):
        self.name = name or (Path(str(source)).stem if isinstance(source, (str, Path))
                             else "volume")
        self.full, coarse = _open_source(source, max_size)
        step = max(1, math.ceil(max(coarse.shape) / max_size))
        self.data = np.ascontiguousarray(_as_float(coarse[::step, ::step, ::step]))

        self.n = np.array(self.data.shape)                   # volume 3D réduit
        self.n_full = n_full = np.array(self.full.shape)
        sp_full = np.asarray(spacing, dtype=float)           # spacing = pleine résolution
        self.sp3d = sp_full * n_full / self.n                # taille d'un voxel réduit
        self.full_res_2d = bool(full_res_2d) and bool((n_full != self.n).any())
        # Curseurs, titres et coordonnées affichées : toujours en indices pleine résolution.
        self.N, self.sp = n_full, sp_full
        self.k3 = step * n_full / np.array(coarse.shape)    # voxels pleine rés. / voxel 3D
        # Coupes 2D : lues dans la source (pleine rés.) ou dans le volume réduit.
        self.src2d = self.full if self.full_res_2d else self.data
        self.max_px_2d = max_px_2d
        self.height_2d = height_2d
        nz, ny, nx = self.n
        Nz, Ny, Nx = self.N
        dz, dy, dx = self.sp
        self._bounds = [0, Nx * dx, 0, Ny * dy, 0, Nz * dz]

        vmin, vmax = float(self.data.min()), float(self.data.max())
        if vmin == vmax:
            vmax = vmin + 1.0
        self.vrange = (vmin, vmax)
        lo, hi = (float(v) for v in np.percentile(self.data, [1, 99.5]))
        if lo >= hi:
            lo, hi = vmin, vmax
        self._default_window = (lo, hi)

        # ---- scène 3D -------------------------------------------------------
        self.plot = k3d.plot(height=height, grid_visible=False, axes_helper=0,
                             camera_auto_fit=True, menu_visibility=True,
                             background_color=0x1E1E1E, label_color=0xDDDDDD)
        common = dict(color_map=_k3d_cmap(cmap), color_range=[lo, hi], bounds=self._bounds)
        self.obj_volume = k3d.volume(self.data, alpha_coef=50, samples=512, **common)
        self.obj_mip = k3d.mip(self.data, visible=False, **common)
        self.obj_slices = k3d.volume_slice(
            self.data, slice_x=nx // 2, slice_y=ny // 2, slice_z=nz // 2,
            visible=False, **common)
        for obj in (self.obj_volume, self.obj_mip, self.obj_slices):
            self.plot += obj

        # ---- contrôles ------------------------------------------------------
        lay = W.Layout(width="320px")
        style = {"description_width": "80px"}
        # lecture disque à chaque mouvement : seulement au relâchement en pleine résolution
        live = not self.full_res_2d

        def islider(desc, n):
            return W.IntSlider(n // 2, 0, n - 1, description=desc, continuous_update=live,
                               layout=lay, style=style)

        def crange(desc, n):
            return W.IntRangeSlider(value=[0, n - 1], min=0, max=n - 1, description=desc,
                                    continuous_update=True, layout=lay, style=style)

        self.w_render = W.ToggleButtons(options=["Volume", "MIP", "Aucun"], value="Volume",
                                        style={"button_width": "92px"})
        self.w_show_slices = W.Checkbox(False, description="Afficher les plans de coupe en 3D",
                                        indent=False, layout=lay)
        self.w_cmap = W.Dropdown(options=list(COLORMAPS), value=cmap,
                                 description="Couleurs", layout=W.Layout(width="215px"),
                                 style=style)
        self.w_reverse = W.Checkbox(False, description="Inverser", indent=False,
                                    layout=W.Layout(width="100px"))
        self.w_window = W.FloatRangeSlider(
            value=[lo, hi], min=vmin, max=vmax, step=(vmax - vmin) / 500,
            description="Fenêtre", continuous_update=False, readout_format=".4g",
            layout=W.Layout(width="335px"), style=style)
        self.w_reset_window = W.Button(description="Réinitialiser la fenêtre", icon="refresh",
                                       layout=lay)
        self.w_alpha = W.FloatLogSlider(value=50, base=10, min=0, max=3,
                                        description="Opacité", layout=lay, style=style)
        self.w_samples = W.SelectionSlider(
            options=[16, 32, 64, 128, 256, 512, 1024, 2048], value=512,
            description="Qualité", layout=lay, style=style,
            tooltip="Échantillons par rayon : bas = rapide mais granuleux")
        self.w_z, self.w_y, self.w_x = (islider("Coupe Z", Nz), islider("Coupe Y", Ny),
                                        islider("Coupe X", Nx))
        self.w_cz, self.w_cy, self.w_cx = (crange("Découpe Z", Nz), crange("Découpe Y", Ny),
                                           crange("Découpe X", Nx))
        self._sl = {0: self.w_z, 1: self.w_y, 2: self.w_x}     # axe -> curseur de coupe
        self._crop = {0: self.w_cz, 1: self.w_cy, 2: self.w_cx}  # axe -> curseur de découpe
        self.w_reset_crop = W.Button(description="Réinitialiser la découpe", icon="expand",
                                     layout=lay)
        self.w_fname = W.Text(value=self.name, description="Nom", layout=lay, style=style)
        self.w_save_html = W.Button(description="HTML", icon="file-code-o",
                                    layout=W.Layout(width="157px"))
        self.w_save_png = W.Button(description="PNG", icon="image",
                                   layout=W.Layout(width="157px"))
        self.w_status = W.HTML(layout=W.Layout(width="320px"))

        self.w_render.observe(self._on_render, "value")
        self.w_show_slices.observe(lambda c: setattr(self.obj_slices, "visible", c.new), "value")
        self.w_cmap.observe(self._on_cmap, "value")
        self.w_reverse.observe(self._on_cmap, "value")
        self.w_window.observe(self._on_window, "value")
        self.w_reset_window.on_click(
            lambda _: setattr(self.w_window, "value", self._default_window))
        self.w_alpha.observe(lambda c: setattr(self.obj_volume, "alpha_coef", c.new), "value")
        self.w_samples.observe(self._on_samples, "value")
        for axis, w in self._sl.items():
            w.observe(lambda _, a=axis: self._on_slice(a), "value")
        for w in self._crop.values():
            w.observe(self._on_crop, "value")
        self.w_reset_crop.on_click(self._reset_crop)
        self.w_save_html.on_click(lambda _: self._guard(self.save_html, self.w_fname.value))
        self.w_save_png.on_click(lambda _: self._guard(self.save_png, self.w_fname.value))

        # ---- histogramme + vues 2D (plotly) ---------------------------------
        self._hist = np.histogram(self.data, bins=128, range=(vmin, vmax))
        self.fig_hist = self._make_hist()
        self._planes: dict = {}  # vue -> (image, taille d'un pixel en indices pleine rés.)
        self.fig_2d = self._make_2d()
        for k in VIEWS:
            self._update_plane(k, overlays=False)
        self._update_overlays()

        # ---- mise en page ---------------------------------------------------
        if self.full_res_2d:
            res = (f"3D : <b>{nx}×{ny}×{nz}</b> (réduit) — "
                   f"2D : <b>{Nx}×{Ny}×{Nz}</b> (pleine résolution)")
        else:
            res = f"<b>{nx}×{ny}×{nz}</b> voxels (x×y×z)" + (
                f" — réduit depuis {n_full[2]}×{n_full[1]}×{n_full[0]}<br>"
                f"<small>curseurs et coordonnées en pleine résolution</small>"
                if (n_full != self.n).any() else "")
        info = W.HTML(f"<div style='line-height:1.4'>{res}<br>"
                      f"valeurs : {vmin:.4g} … {vmax:.4g}</div>", layout=lay)

        def section(*children):
            return W.VBox(list(children), layout=W.Layout(padding="6px 0"))

        tabs = W.Tab(children=[
            section(self.w_render, W.HBox([self.w_cmap, self.w_reverse]), self.w_window,
                    self.fig_hist, self.w_reset_window, self.w_alpha, self.w_samples),
            section(self.w_show_slices, self.w_x, self.w_y, self.w_z,
                    W.HTML("<b>Découpe du volume</b>", layout=W.Layout(margin="8px 0 0 0")),
                    self.w_cx, self.w_cy, self.w_cz, self.w_reset_crop),
            section(self.w_fname, W.HBox([self.w_save_html, self.w_save_png]), self.w_status),
        ])
        for i, t in enumerate(("Rendu", "Coupes", "Export")):
            tabs.set_title(i, t)
        tip = W.HTML("<small style='color:#666'>Clic dans une coupe : y placer les autres "
                     "coupes. Glisser sur l'histogramme : régler la fenêtre. Glisser un "
                     "rectangle dans une coupe : zoomer (double-clic pour revenir).</small>",
                     layout=lay)
        panel = W.VBox([info, tabs, tip],
                       layout=W.Layout(width="350px", min_width="350px", height=f"{height}px",
                                       overflow_y="auto", padding="0 0 0 10px"))
        self.plot.layout = W.Layout(flex="1 1 auto", width="auto")
        self.ui = W.VBox([W.HBox([self.plot, panel], layout=W.Layout(width="100%")),
                          self.fig_2d],
                         layout=W.Layout(width="100%"))

    # ---- conversions --------------------------------------------------------
    def _to3d(self, axis: int, i: int) -> int:
        """Indice pleine résolution -> indice dans le volume 3D réduit."""
        return int(min(self.n[axis] - 1, max(0, int(i // self.k3[axis]))))

    def _plane_full(self, key) -> int:
        """Indice pleine résolution du plan réellement affiché dans la vue `key`."""
        axis = AXES.index(key)
        v = self._sl[axis].value
        return int(v) if self.full_res_2d else int(round(self._to3d(axis, v) * self.k3[axis]))

    def _extent(self, axis: int) -> tuple[float, float]:
        """Bornes d'affichage (indices pleine résolution) le long d'un axe."""
        if self.full_res_2d:
            return -0.5, self.N[axis] - 0.5
        return -0.5 * self.k3[axis], (self.n[axis] - 0.5) * self.k3[axis]

    # ---- figures plotly -----------------------------------------------------
    def _make_hist(self):
        counts, edges = self._hist
        centers = (edges[:-1] + edges[1:]) / 2
        fig = go.FigureWidget(
            data=[go.Bar(x=centers, y=np.log1p(counts), marker_color="#9a9a9a",
                         marker_line_width=0, hovertemplate="%{x:.4g}<extra></extra>")],
            layout=go.Layout(
                width=320, height=110, margin=dict(l=4, r=4, t=4, b=22), bargap=0,
                dragmode="select", selectdirection="h", plot_bgcolor="white",
                yaxis=dict(visible=False, fixedrange=True),
                xaxis=dict(tickfont=dict(size=9), fixedrange=True),
                shapes=[self._window_shape()]))
        fig.data[0].on_selection(self._on_hist_select)
        return fig

    def _window_shape(self):
        lo, hi = self.w_window.value
        return dict(type="rect", xref="x", yref="paper", x0=lo, x1=hi, y0=0, y1=1,
                    fillcolor="rgba(31,119,180,0.25)", line_width=0, layer="below")

    def _make_2d(self):
        """Une figure, 3 sous-graphiques côte à côte, largeur = celle de la cellule."""
        ratios = []
        for key in VIEWS:  # largeur relative de chaque vue à hauteur égale
            r, c = ROWS_COLS[key]
            ratios.append((self.N[c] * self.sp[c]) / (self.N[r] * self.sp[r]))
        base = make_subplots(rows=1, cols=3, column_widths=ratios, horizontal_spacing=0.02,
                             subplot_titles=[TITLES[k] for k in VIEWS])
        fig = go.FigureWidget(base)
        lo, hi = self.w_window.value
        cscale = _plotly_colorscale(self.w_cmap.value)
        for i, key in enumerate(VIEWS):
            r, c = ROWS_COLS[key]
            fig.add_trace(go.Heatmap(zmin=lo, zmax=hi, colorscale=cscale, showscale=False),
                          row=1, col=i + 1)
            sfx = "" if i == 0 else str(i + 1)
            fig.layout[f"xaxis{sfx}"].update(visible=False, range=list(self._extent(c)),
                                              constrain="domain")
            fig.layout[f"yaxis{sfx}"].update(visible=False, range=list(self._extent(r)),
                                              constrain="domain", scaleanchor=f"x{sfx}",
                                              scaleratio=self.sp[r] / self.sp[c])
            fig.data[i].on_click(lambda tr, pts, st, k=key: self._on_click_2d(k, pts))
        fig.update_layout(autosize=True, height=self.height_2d, plot_bgcolor="white",
                          margin=dict(l=10, r=10, t=30, b=10), dragmode="zoom",
                          hovermode="closest")
        for ann in fig.layout.annotations:
            ann.font.size = 12
        fig.layout.width = None
        # responsive : la figure suit la largeur de la cellule dès le premier affichage
        fig._config = {"responsive": True, "displaylogo": False}
        return fig

    def _read_plane(self, key):
        """Lit le plan courant de la vue `key`.

        Renvoie (image, (d_lignes, d_colonnes)) : taille d'un pixel de l'image en indices
        pleine résolution (pas de lecture en pleine rés., facteur de réduction sinon).
        """
        axis = AXES.index(key)
        r, c = ROWS_COLS[key]
        if self.full_res_2d:
            s = max(1, math.ceil(max(self.N[r], self.N[c]) / self.max_px_2d))
            idx = [slice(None, None, s)] * 3
            idx[axis] = int(self._sl[axis].value)
            return _as_float(self.src2d[tuple(idx)]), (s, s)
        idx = [slice(None)] * 3
        idx[axis] = self._to3d(axis, self._sl[axis].value)
        return self.data[tuple(idx)], (self.k3[r], self.k3[c])

    def _title(self, key):
        return f"{TITLES[key]} ({key} = {self._plane_full(key)})"

    def _shapes(self, key, i):
        sfx = "" if i == 0 else str(i + 1)
        ref = dict(xref=f"x{sfx}", yref=f"y{sfx}")
        r, c = ROWS_COLS[key]
        (r0, r1), (c0, c1) = self._crop[r].value, self._crop[c].value
        (X0, X1), (Y0, Y1) = self._extent(c), self._extent(r)
        rects = [(X0, c0 - 0.5, Y0, Y1), (c1 + 0.5, X1, Y0, Y1),
                 (c0 - 0.5, c1 + 0.5, Y0, r0 - 0.5), (c0 - 0.5, c1 + 0.5, r1 + 0.5, Y1)]
        shapes = [dict(type="rect", x0=a, x1=b, y0=y0, y1=y1, fillcolor=DIM, line_width=0, **ref)
                  for a, b, y0, y1 in rects if b > a and y1 > y0]
        cc, cr = self._sl[c].value, self._sl[r].value
        line = dict(color=CROSS, width=1)
        shapes += [dict(type="line", x0=cc, x1=cc, y0=Y0, y1=Y1, line=line, **ref),
                   dict(type="line", x0=X0, x1=X1, y0=cr, y1=cr, line=line, **ref)]
        return shapes

    def _update_plane(self, key, overlays=True):
        """Relit le plan de la vue `key` et met à jour la figure."""
        img, (dr, dc) = self._read_plane(key)
        self._planes[key] = (img, (dr, dc))
        r, c = ROWS_COLS[key]
        hm = self.fig_2d.data[VIEWS.index(key)]
        with self.fig_2d.batch_update():
            hm.z = img
            hm.x0, hm.dx, hm.y0, hm.dy = 0, float(dc), 0, float(dr)
            hm.hovertemplate = (f"x/y/z en pleine résolution<br>"
                                f"{AXES[c]} = %{{x:.0f}}<br>{AXES[r]} = %{{y:.0f}}<br>"
                                f"{key} = {self._plane_full(key)}<br>"
                                f"valeur = %{{z:.6~g}}<extra></extra>")
        if overlays:
            self._update_overlays()

    def _update_overlays(self):
        """Réticules, zones découpées et titres (sans relire les données)."""
        shapes = []
        for i, key in enumerate(VIEWS):
            shapes += self._shapes(key, i)
        with self.fig_2d.batch_update():
            self.fig_2d.layout.shapes = shapes
            for i, key in enumerate(VIEWS):
                self.fig_2d.layout.annotations[i].text = self._title(key)

    def _update_style(self):
        lo, hi = self.w_window.value
        cscale = _plotly_colorscale(self.w_cmap.value, self.w_reverse.value)
        with self.fig_2d.batch_update():
            for hm in self.fig_2d.data:
                hm.zmin, hm.zmax = lo, hi
                hm.colorscale = cscale

    # ---- callbacks ----------------------------------------------------------
    def _on_render(self, change):
        self.obj_volume.visible = change.new == "Volume"
        self.obj_mip.visible = change.new == "MIP"
        self.w_alpha.disabled = change.new != "Volume"
        if change.new == "Aucun" and not self.w_show_slices.value:
            self.w_show_slices.value = True

    def _rebuild_slices(self, color_map):
        """k3d ne sait pas changer la palette d'un volume_slice existant : on le recrée."""
        old = self.obj_slices
        new = k3d.volume_slice(
            self.data, slice_x=old.slice_x, slice_y=old.slice_y, slice_z=old.slice_z,
            visible=old.visible, color_map=color_map, color_range=list(old.color_range),
            bounds=self._bounds)
        self.plot -= old
        self.plot += new
        self.obj_slices = new
        old.close()

    def _on_cmap(self, _=None):
        self._update_style()  # vues 2D d'abord : elles ne dépendent pas de la 3D
        cm = _k3d_cmap(self.w_cmap.value, self.w_reverse.value)
        self.obj_volume.color_map = cm
        self.obj_mip.color_map = cm
        self._rebuild_slices(cm)

    def _on_window(self, change):
        lo, hi = change.new
        if lo >= hi:
            return
        self.fig_hist.layout.shapes = [self._window_shape()]
        self._update_style()
        for obj in (self.obj_volume, self.obj_mip, self.obj_slices):
            obj.color_range = [lo, hi]

    def _on_hist_select(self, trace, points, selector):
        xr = getattr(selector, "xrange", None)
        if not xr and points.xs:
            xr = (min(points.xs), max(points.xs))
        if xr:
            vmin, vmax = self.vrange
            lo, hi = max(vmin, min(xr)), min(vmax, max(xr))
            if hi > lo:
                self.w_window.value = (lo, hi)
        self.fig_hist.layout.selections = ()

    def _on_samples(self, change):
        self.obj_volume.samples = change.new
        self.obj_mip.samples = change.new

    def _on_slice(self, axis: int):
        setattr(self.obj_slices, f"slice_{AXES[axis]}", self._to3d(axis, self._sl[axis].value))
        self._update_plane(AXES[axis])   # seule cette vue change de plan ; réticules partout

    def _on_click_2d(self, key, points):
        if not points.xs:
            return
        r, c = ROWS_COLS[key]
        for axis, v in ((c, points.xs[0]), (r, points.ys[0])):
            self._sl[axis].value = int(np.clip(round(v), 0, self.N[axis] - 1))

    def _on_crop(self, _=None):
        """Découpe = plans de clipping k3d (voxel i couvre [i, i+1] * spacing)."""
        planes = []
        for axis in range(3):
            a, b = self._crop[axis].value
            k = 2 - axis                      # composante x/y/z dans le repère k3d
            d = self.sp[axis]
            if a > 0:                          # on garde coord >= a*d
                normal = [0.0, 0.0, 0.0]
                normal[k] = 1.0
                planes.append(normal + [float(-a * d)])
            if b < self.N[axis] - 1:           # on garde coord <= (b+1)*d
                normal = [0.0, 0.0, 0.0]
                normal[k] = -1.0
                planes.append(normal + [float((b + 1) * d)])
        self.plot.clipping_planes = planes
        self._update_overlays()

    def _reset_crop(self, _=None):
        for axis, w in self._crop.items():
            w.value = (0, int(self.N[axis]) - 1)

    # ---- export -------------------------------------------------------------
    def _guard(self, fn, *args):
        try:
            fn(*args)
        except Exception as exc:  # affiché dans le panneau plutôt que perdu
            self.w_status.value = f"<span style='color:#c00'>❌ {html.escape(str(exc))}</span>"

    def _params_text(self):
        lo, hi = self.w_window.value
        Nz, Ny, Nx = self.N
        cmap = self.w_cmap.value + (" inversée" if self.w_reverse.value else "")
        return (f"{self.name} — {Nx}×{Ny}×{Nz} voxels"
                + (" (coupes 2D pleine résolution)" if self.full_res_2d else "")
                + f" — fenêtre [{lo:.4g}, {hi:.4g}] — palette {cmap}"
                + f" — coupes x={self.w_x.value}, y={self.w_y.value}, z={self.w_z.value}"
                + f" — découpe x{list(self.w_cx.value)} y{list(self.w_cy.value)}"
                  f" z{list(self.w_cz.value)}")

    def _snapshot_3d(self) -> str:
        """Snapshot k3d autonome ne contenant que les objets visibles (fichier plus léger)."""
        p = self.plot
        snap = k3d.plot(height=600, grid_visible=False, axes_helper=0,
                        background_color=p.background_color, label_color=p.label_color,
                        camera_auto_fit=not p.camera, menu_visibility=True)
        shown = [o for o in (self.obj_volume, self.obj_mip, self.obj_slices) if o.visible]
        for obj in shown:
            snap += obj
        if p.camera:
            snap.camera = list(p.camera)
        snap.clipping_planes = list(p.clipping_planes)
        try:
            return snap.get_snapshot()
        finally:
            for obj in shown:
                snap -= obj
            snap.close()

    def save_html(self, path) -> Path:
        """Page HTML autonome (hors ligne) : scène 3D interactive + vues 2D plotly."""
        path = Path(path).with_suffix(".html").resolve()
        snapshot = self._snapshot_3d()  # k3d embarqué dans la page
        fig = go.Figure(self.fig_2d)
        fig.layout.width = None
        fig_html = fig.to_html(full_html=False, include_plotlyjs=True,  # plotly.js embarqué
                               default_width="100%", default_height=f"{self.height_2d}px",
                               config={"displaylogo": False, "responsive": True})
        doc = f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><title>{html.escape(self.name)}</title>
<style>
 body {{ font-family: system-ui, sans-serif; margin: 16px; background: #fafafa; }}
 h1 {{ font-size: 18px; margin: 0 0 4px; }} p {{ color: #555; font-size: 13px; margin: 0 0 10px; }}
 iframe {{ width: 100%; height: 620px; border: 0; background: #1e1e1e; }}
</style></head><body>
<h1>{html.escape(self.name)}</h1>
<p>{html.escape(self._params_text())}<br>Exporté le {datetime.now():%Y-%m-%d %H:%M}</p>
<iframe srcdoc="{html.escape(snapshot, quote=True)}"></iframe>
<div style="margin-top:8px">{fig_html}</div>
</body></html>"""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(doc, encoding="utf-8")
        self.w_status.value = f"✅ HTML : <code>{html.escape(str(path))}</code>"
        return path

    def _slices_image(self) -> Image.Image:
        """Les 3 vues 2D (palette, fenêtre, réticule, découpe) assemblées en une image."""
        lo, hi = self.w_window.value
        cm = _mpl_cmap(self.w_cmap.value, self.w_reverse.value)
        tiles = []
        for key in VIEWS:
            img, (dr, dc) = self._planes[key]
            r, c = ROWS_COLS[key]
            rgb = (cm(np.clip((img - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)
            (r0, r1), (c0, c1) = self._crop[r].value, self._crop[c].value
            outside = np.ones(img.shape, bool)
            outside[int(r0 // dr):int(r1 // dr) + 1, int(c0 // dc):int(c1 // dc) + 1] = False
            rgb[outside] = (rgb[outside] * 0.35).astype(np.uint8)
            rgb[:, min(img.shape[1] - 1, int(self._sl[c].value // dc))] = (255, 215, 0)
            rgb[min(img.shape[0] - 1, int(self._sl[r].value // dr)), :] = (255, 215, 0)
            h_phys, w_phys = img.shape[0] * dr * self.sp[r], img.shape[1] * dc * self.sp[c]
            # au moins la résolution des données, au plus ~2048 px de côté
            scale = min(2048, max(600, max(img.shape))) / max(h_phys, w_phys)
            size = (max(1, round(w_phys * scale)), max(1, round(h_phys * scale)))
            tiles.append((self._title(key),
                          Image.fromarray(np.flipud(rgb)).resize(size, Image.NEAREST)))
        pad, top = 16, 28
        W_ = sum(t.width for _, t in tiles) + pad * (len(tiles) + 1)
        H_ = max(t.height for _, t in tiles) + top + pad
        canvas = Image.new("RGB", (W_, H_), "white")
        draw = ImageDraw.Draw(canvas)
        x = pad
        for title, tile in tiles:
            draw.text((x, 8), title, fill="black")
            canvas.paste(tile, (x, top))
            x += tile.width + pad
        return canvas

    def save_png(self, path) -> Path:
        """<nom>_coupes.png (immédiat) + <nom>_3d.png (capture de la vue 3D affichée).

        La capture 3D est faite par le navigateur : le viewer doit être affiché, et le
        fichier apparaît une fois la cellule terminée.
        """
        base = Path(path).resolve()
        if base.suffix.lower() == ".png":
            base = base.with_suffix("")
        base.parent.mkdir(parents=True, exist_ok=True)
        p2d = base.with_name(base.name + "_coupes.png")
        p3d = base.with_name(base.name + "_3d.png")
        self._slices_image().save(p2d)
        self.w_status.value = (f"✅ PNG : <code>{html.escape(p2d.name)}</code><br>"
                               f"⏳ capture 3D en cours…")

        def _got(change):
            if not change.new:
                return
            self.plot.unobserve(_got, "screenshot")
            p3d.write_bytes(base64.b64decode(change.new))
            self.w_status.value = (f"✅ PNG : <code>{html.escape(p2d.name)}</code>, "
                                   f"<code>{html.escape(p3d.name)}</code><br>"
                                   f"<small>{html.escape(str(base.parent))}</small>")

        self.plot.screenshot = ""
        self.plot.observe(_got, "screenshot")
        self.plot.fetch_screenshot()
        return p2d

    # ---- affichage notebook -------------------------------------------------
    def _repr_mimebundle_(self, **kwargs):
        # Plotly dessine d'abord à 700 px faute de connaître la largeur de la cellule :
        # un relayout peu après l'affichage lui fait reprendre toute la largeur.
        for delay in (0.8, 2.5):
            threading.Timer(delay, self._refit_2d).start()
        return self.ui._repr_mimebundle_(**kwargs)

    def _refit_2d(self):
        try:
            m = self.fig_2d.layout.margin.r
            self.fig_2d.layout.margin.r = m + 1
            self.fig_2d.layout.margin.r = m
        except Exception:
            pass


def view(source, spacing=(1.0, 1.0, 1.0), max_size: int = 256, cmap: str = "Gris",
         height: int = 600, name: str | None = None, full_res_2d: bool = False,
         max_px_2d: int = 1024, height_2d: int = 420) -> Viewer:
    """Affiche un volume 3D (chemin zarr, zarr.Array/Group ou numpy (z, y, x)).

    spacing     : taille des voxels (dz, dy, dx) de la pleine résolution.
    max_size    : nombre max de voxels par axe pour la 3D (256 conseillé, 512 si ça suit).
    cmap        : palette de départ (Gris, Os, Viridis, Inferno, Magma, Plasma, Jet, Coolwarm).
    height      : hauteur (px) de la vue 3D et du panneau de réglages.
    name        : nom utilisé pour les exports (par défaut : nom du fichier).
    full_res_2d : lit les coupes 2D en pleine résolution dans la source (mises à jour
                  au relâchement des curseurs, car chaque coupe est lue sur le disque).
    max_px_2d   : taille max (px) d'une coupe 2D pleine résolution ; au-delà, un pixel
                  sur deux (trois…) est lu pour que le navigateur reste fluide.
    height_2d   : hauteur (px) de la bande des coupes 2D (elle prend toute la largeur).
    """
    return Viewer(source, spacing=spacing, max_size=max_size, cmap=cmap, height=height,
                  name=name, full_res_2d=full_res_2d, max_px_2d=max_px_2d,
                  height_2d=height_2d)


    """Profil d'intensité moyenne le long de Z + coupe longitudinale au-dessus, axe Z partagé.

    import dask.array as da
    from profil_viewer import profil_viewer

    z = da.from_zarr("data_working/cyl_1.zarr")
    moyennes = z.mean(axis=(1, 2)).compute()   # facultatif : calculé sinon
    profil_viewer(z, moyennes)

Disposition :
    ┌───────────────────────────────┬──────────────┐
    │ coupe longitudinale (Z →)     │              │
    ├───────────────────────────────┤ tranche      │
    │ moyenne par tranche (Z →)     │ axiale en Z  │
    └───────────────────────────────┴──────────────┘
Le trait rouge marque la tranche courante sur la coupe et sur la courbe.
Clic sur la courbe ou la coupe longitudinale : change de tranche.
Clic sur la tranche axiale : déplace la coupe longitudinale (trait jaune).

Dépendances : numpy, plotly, ipywidgets (+ dask ou zarr pour les gros volumes).
"""

import math
import threading

import ipywidgets as W
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _np(a) -> np.ndarray:
    """dask / zarr / numpy -> numpy float32."""
    if hasattr(a, "compute"):
        a = a.compute()
    return np.asarray(a, dtype=np.float32)


def _sample(vol, n: int = 64) -> np.ndarray:
    """Petit échantillon régulier du volume (pour la fenêtre de contraste)."""
    s = [max(1, math.ceil(d / n)) for d in vol.shape]
    return _np(vol[::s[0], ::s[1], ::s[2]])


def profil_viewer(vol, moyennes=None, cut: str = "y", max_px: int = 1000,
                  window: tuple[float, float] | None = None, colorscale: str = "gray",
                  height: int = 650, spacing=(1.0, 1.0, 1.0)):
    """Affiche le profil moyen par tranche Z sous une coupe longitudinale.

    vol        : volume (Z, Y, X) — dask.array, zarr.Array ou numpy.
    moyennes   : moyenne par tranche (longueur Z) ; calculée si None.
    cut        : plan de la coupe longitudinale : "y" (plan Z-X à y fixé) ou "x" (plan Z-Y).
    max_px     : taille max (px) des images affichées (au-delà, 1 pixel sur 2, 3…).
    window     : (min, max) de la palette, identique pour toutes les tranches ;
                 par défaut percentiles 1–99,5 d'un échantillon du volume.
    spacing    : taille des voxels (dz, dy, dx), pour les proportions de la tranche axiale.
    """
    nz, ny, nx = vol.shape
    if moyennes is None:
        print("Calcul du profil d'intensité…")
        moyennes = _np(vol.mean(axis=(1, 2))) if hasattr(vol, "mean") else \
            np.array([_np(vol[i]).mean() for i in range(nz)])
    moyennes = np.asarray(moyennes, dtype=float)
    if len(moyennes) != nz:
        raise ValueError(f"moyennes a {len(moyennes)} valeurs, le volume a {nz} tranches.")
    if window is None:
        window = tuple(float(v) for v in np.percentile(_sample(vol), [1, 99.5]))
    lo, hi = window
    cut_axis = {"y": 1, "x": 2}[cut]
    other = 2 if cut_axis == 1 else 1           # axe vertical de la coupe longitudinale
    n_other = vol.shape[other]
    other_name = "xyz"[2 - other]               # 2 -> x, 1 -> y

    sz = max(1, math.ceil(nz / max_px))          # pas le long de Z (coupe longitudinale)
    so = max(1, math.ceil(n_other / max_px))     # pas sur l'autre axe
    sa = max(1, math.ceil(max(ny, nx) / max_px))  # pas dans la tranche axiale

    def long_cut(pos):
        idx = [slice(None, None, sz), slice(None, None, so), slice(None, None, so)]
        idx[cut_axis] = pos
        return _np(vol[tuple(idx)]).T            # (autre axe, Z) : Z à l'horizontale

    def axial(z):
        return _np(vol[z, ::sa, ::sa])

    # ---- figure : 2 lignes à gauche (Z partagé), tranche axiale à droite ----------
    fig = go.FigureWidget(make_subplots(
        rows=2, cols=2, column_widths=[0.68, 0.32], row_heights=[0.5, 0.5],
        specs=[[{}, {"rowspan": 2}], [{}, None]],
        horizontal_spacing=0.06, vertical_spacing=0.04,
        subplot_titles=(f"Coupe longitudinale ({cut} = {vol.shape[cut_axis] // 2})",
                        f"Tranche axiale (z = {nz // 2})", "")))
    # numérotation plotly : (1,1) -> x/y ; (1,2) -> x2/y2 ; (2,1) -> x3/y3
    z0, c0 = nz // 2, vol.shape[cut_axis] // 2
    fig.add_trace(go.Heatmap(
        z=long_cut(c0), x0=0, dx=sz, y0=0, dy=so, zmin=lo, zmax=hi, colorscale=colorscale,
        showscale=False, hovertemplate=f"z = %{{x}}<br>{other_name} = %{{y}}<br>"
                                       "valeur = %{z:.6~g}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=np.arange(nz), y=moyennes, mode="lines", line=dict(color="royalblue", width=2),
        hovertemplate="z = %{x}<br>moyenne = %{y:.6~g}<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=[z0], y=[moyennes[z0]], mode="markers", hoverinfo="skip",
        marker=dict(color="red", size=9)), row=2, col=1)
    fig.add_trace(go.Heatmap(
        z=axial(z0), x0=0, dx=sa, y0=0, dy=sa, zmin=lo, zmax=hi, colorscale=colorscale,
        showscale=False, hovertemplate="x = %{x}<br>y = %{y}<br>"
                                       "valeur = %{z:.6~g}<extra></extra>"), row=1, col=2)

    fig.update_xaxes(matches="x", row=2, col=1)          # même axe Z en haut et en bas
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    fig.update_xaxes(title_text="z (tranche)", row=2, col=1)
    fig.update_yaxes(title_text=f"{other_name} (pixels)", row=1, col=1)
    fig.update_yaxes(title_text="Intensité moyenne", row=2, col=1)
    fig.update_xaxes(title_text="x (pixels)", constrain="domain", row=1, col=2)
    fig.update_yaxes(title_text="y (pixels)", constrain="domain", scaleanchor="x2",
                     scaleratio=spacing[1] / spacing[2], row=1, col=2)
    fig.update_layout(template="plotly_white", height=height, showlegend=False,
                      margin=dict(l=60, r=20, t=40, b=50), autosize=True)
    fig._config = {"responsive": True, "displaylogo": False}

    def shapes(z, c):
        red = dict(color="red", width=1.5, dash="dash")
        yellow = dict(color="gold", width=1.5)
        cut_line = (dict(type="line", xref="x2", yref="y2 domain", x0=c, x1=c, y0=0, y1=1,
                         line=yellow) if cut == "x" else
                    dict(type="line", xref="x2 domain", yref="y2", x0=0, x1=1, y0=c, y1=c,
                         line=yellow))
        return [dict(type="line", xref="x", yref="y domain", x0=z, x1=z, y0=0, y1=1, line=red),
                dict(type="line", xref="x3", yref="y3 domain", x0=z, x1=z, y0=0, y1=1,
                     line=red),
                cut_line]

    fig.layout.shapes = shapes(z0, c0)

    # ---- contrôles ---------------------------------------------------------------
    w_z = W.IntSlider(z0, 0, nz - 1, description="Tranche z", continuous_update=True,
                      layout=W.Layout(width="60%"))
    w_c = W.IntSlider(c0, 0, vol.shape[cut_axis] - 1, description=f"Coupe {cut}",
                      continuous_update=False, layout=W.Layout(width="60%"))
    info = W.HTML()

    def show_info():
        z = w_z.value
        info.value = (f"<b>z = {z}</b> &nbsp; moyenne = <b>{moyennes[z]:.6g}</b> "
                      f"&nbsp; <span style='color:#888'>(fenêtre {lo:.4g} – {hi:.4g})</span>")

    def on_z(_=None):
        z = w_z.value
        with fig.batch_update():
            fig.data[3].z = axial(z)
            fig.data[2].x, fig.data[2].y = [z], [moyennes[z]]
            fig.layout.annotations[1].text = f"Tranche axiale (z = {z})"
            fig.layout.shapes = shapes(z, w_c.value)
        show_info()

    def on_c(_=None):
        c = w_c.value
        with fig.batch_update():
            fig.data[0].z = long_cut(c)
            fig.layout.annotations[0].text = f"Coupe longitudinale ({cut} = {c})"
            fig.layout.shapes = shapes(w_z.value, c)

    def click_z(trace, points, state):
        if points.xs:
            w_z.value = int(np.clip(round(points.xs[0]), 0, nz - 1))

    def click_axial(trace, points, state):
        if points.xs:
            pos = points.xs[0] if cut == "x" else points.ys[0]
            w_c.value = int(np.clip(round(pos), 0, vol.shape[cut_axis] - 1))

    w_z.observe(on_z, "value")
    w_c.observe(on_c, "value")
    fig.data[0].on_click(click_z)
    fig.data[1].on_click(click_z)
    fig.data[3].on_click(click_axial)
    show_info()

    def refit():  # plotly dessine d'abord à 700 px : on le relance à la largeur de la cellule
        try:
            m = fig.layout.margin.r
            fig.layout.margin.r = m + 1
            fig.layout.margin.r = m
        except Exception:
            pass

    for delay in (0.8, 2.5):
        threading.Timer(delay, refit).start()

    ui = W.VBox([fig, w_z, w_c, info], layout=W.Layout(width="100%"))
    ui.fig = fig  # accès à la figure (ex. ui.fig.write_image / write_html)
    return ui

import os
import shutil

import dask.array as da
import zarr
from zarr.storage import ZipStore


def save_to_zarr_zip(zip_path: str, data, chunk_z: int = 128,
                     overwrite: bool = False) -> str:
    """
    Enregistre un volume 3D (numpy ou dask) dans un fichier .zarr.zip.
    Chunks : (chunk_z, Y entier, X entier).
    overwrite=False -> erreur si zip_path existe déjà.
    """
    if data.ndim != 3:
        raise ValueError(f"Volume 3D attendu, forme reçue : {data.shape}")
    if 0 in data.shape:
        raise ValueError(f"Volume vide : {data.shape} (vérifie le crop / l'ordre des axes)")

    if os.path.exists(zip_path):
        if not overwrite:
            raise FileExistsError(f"{zip_path} existe déjà. Utilise overwrite=True.")
        print(f"⚠ {zip_path} existe déjà et va être remplacé.")
        if os.path.isdir(zip_path):
            shutil.rmtree(zip_path)
        else:
            os.remove(zip_path)

    nz, ny, nx = data.shape
    chunks = (min(chunk_z, nz), ny, nx)

    store = ZipStore(zip_path, mode="w")
    try:
        if isinstance(data, da.Array):
            data.rechunk(chunks).to_zarr(store)
        else:
            z = zarr.create_array(store=store, shape=data.shape,
                                  chunks=chunks, dtype=data.dtype)
            z[:] = data
    except BaseException:
        store.close()
        if os.path.exists(zip_path):
            os.remove(zip_path)   # pas de zip à moitié écrit
        raise
    store.close()

    print(f"Sauvegarde réussie : {zip_path}  {data.shape} {data.dtype}")
    return zip_path

