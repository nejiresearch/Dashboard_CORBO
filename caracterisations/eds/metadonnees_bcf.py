"""Extrait d'un ou plusieurs .bcf (Bruker ESPRIT) de quoi se passer du fichier brut :

  <sortie>_metadonnees.json   conditions d'acquisition de chaque zone
  <sortie>_spectres.csv       spectre somme de chaque zone (zone, energie_keV, coups)

Les .bcf ne sont pas modifiés.

Dans le notebook, avec le dictionnaire `paths` déjà défini :

    from metadonnees_bcf import extraire

    extraire(paths, "data/C12_eds",
             traitement={"xray_lines": xray_lines, "fenetres_fond_keV": FENETRES})

Dépendances : hyperspy, exspy, pandas.
"""
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import hyperspy.api as hs
import pandas as pd

# nom dans le JSON : (arbre HyperSpy, chemin du champ)
CHAMPS = {
    "date":                       ("m", "General.date"),
    "heure":                      ("m", "General.time"),
    "tension_kV":                 ("m", "Acquisition_instrument.SEM.beam_energy"),
    "grandissement":              ("m", "Acquisition_instrument.SEM.magnification"),
    "distance_travail_mm":        ("o", "Microscope.WD"),
    "inclinaison_deg":            ("m", "Acquisition_instrument.SEM.Stage.tilt_alpha"),
    "detecteur":                  ("m", "Acquisition_instrument.SEM.Detector.EDS.detector_type"),
    "angle_emergence_deg":        ("m", "Acquisition_instrument.SEM.Detector.EDS.elevation_angle"),
    "resolution_MnKa_eV":         ("m", "Acquisition_instrument.SEM.Detector.EDS.energy_resolution_MnKa"),
    "temps_reel_s":               ("m", "Acquisition_instrument.SEM.Detector.EDS.real_time"),
    "temps_actif_s":              ("m", "Acquisition_instrument.SEM.Detector.EDS.live_time"),
    "temps_mise_en_forme":        ("o", "Hardware.ShapingTime"),
    "moyennage_pixel":            ("o", "DSP Configuration.PixelAverage"),
}

# absents des .bcf : à remplir à la main dans le JSON
A_COMPLETER = ["courant_faisceau_nA", "metallisation", "polissage", "microscope"]


def _simple(v):
    """Type compatible JSON (les scalaires numpy sont convertis)."""
    return v.item() if hasattr(v, "item") else v


def _lire(arbre, chemin):
    """Valeur au bout de 'a.b.c' dans des dictionnaires imbriqués, sinon None."""
    for cle in chemin.split("."):
        if not isinstance(arbre, dict) or cle not in arbre:
            return None
        arbre = arbre[cle]
    return _simple(arbre)


def _sha256(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for morceau in iter(lambda: f.read(1 << 20), b""):
            h.update(morceau)
    return h.hexdigest()


def lire_bcf(chemin):
    """(métadonnées, spectre somme) d'un .bcf contenant un seul signal EDS."""
    signaux = hs.load(str(chemin))
    signaux = signaux if isinstance(signaux, list) else [signaux]
    eds = [s for s in signaux if s.metadata.Signal.signal_type.startswith("EDS")]
    if len(eds) != 1:
        raise ValueError(f"{len(eds)} signaux EDS trouvés dans {chemin}")
    s = eds[0]

    arbres = {"m": s.metadata.as_dictionary(), "o": s.original_metadata.as_dictionary()}
    x, y = s.axes_manager.navigation_axes
    energie = s.axes_manager.signal_axes[0]
    somme = s.sum().data
    npix = x.size * y.size

    meta = {"fichier": "/".join(Path(chemin).parts[-2:]), "sha256": _sha256(chemin)}
    meta |= {nom: _lire(arbres[a], c) for nom, (a, c) in CHAMPS.items()}
    meta |= {
        "carte_pixels": [int(x.size), int(y.size)],
        "taille_pixel": [float(x.scale), float(y.scale)],
        "unite_pixel": str(x.units),
        "champ": [float(x.size * x.scale), float(y.size * y.scale)],
        "canaux": int(energie.size),
        "keV_par_canal": float(energie.scale),
        "decalage_keV": float(energie.offset),
        "coups_moyens_par_pixel": round(float(somme.sum()) / npix, 1),
    }
    meta |= dict.fromkeys(A_COMPLETER)
    return meta, pd.DataFrame({"energie_keV": energie.axis.round(5), "coups": somme})


def extraire(paths, sortie, traitement=None):
    """Écrit les deux fichiers et renvoie un tableau de contrôle.

    paths      : {zone: chemin du .bcf}
    sortie     : préfixe des fichiers, par exemple "data/C12_eds"
    traitement : réglages à garder avec les données (raies, fenêtres de fond...)
    """
    zones, spectres = {}, []
    for zone, chemin in paths.items():
        zones[zone], spectre = lire_bcf(chemin)
        spectre.insert(0, "zone", zone)
        spectres.append(spectre)

    contenu = {
        "versions": {p: version(p) for p in ("hyperspy", "exspy", "rosettasciio")},
        "traitement": traitement or {},
        "zones": zones,
    }
    json_, csv = Path(f"{sortie}_metadonnees.json"), Path(f"{sortie}_spectres.csv")
    json_.parent.mkdir(parents=True, exist_ok=True)
    if json_.exists():   # garde ce qui a été rempli à la main
        anciennes = json.loads(json_.read_text(encoding="utf-8")).get("zones", {})
        for zone, meta in zones.items():
            for champ in A_COMPLETER:
                meta[champ] = anciennes.get(zone, {}).get(champ)
    json_.write_text(json.dumps(contenu, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.concat(spectres).to_csv(csv, index=False)

    tableau = pd.DataFrame(zones)
    # champs qui diffèrent d'une zone à l'autre : à regarder en premier
    tableau["identique"] = [len({json.dumps(v) for v in ligne}) == 1
                            for ligne in tableau.to_numpy()]
    return tableau
