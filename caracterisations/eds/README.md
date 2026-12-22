# MEB-EDS du cube C12

Comparaison du rapport d'intensités nettes Ca Kα / Si Kα entre quatre zones du cube, dans la matrice et dans les agglomérats de fumée de silice.

![Figure EDS](figures/Fig_EDS_C12.png)

## Zones

Les noms se rapportent au coulage, pas à la position dans l'enceinte.

| Code | Nom dans la figure | Emplacement |
|---|---|---|
| `center` | Core | Cœur non carbonaté |
| `bottom` | Mould base | Fond du moule (profondeur à préciser) |
| `top` | Casting face, 4 mm | Face de remplissage, à 4 mm |
| `top_deg` | Casting face, 1 mm | Face de remplissage, à 1 mm |

## Acquisition

ZEISS EVO 25, détecteur Bruker XFlash 30E, 15 kV, ×200, 3001 s par carte. Une carte de 256 × 192 pixels par zone (568 × 426 µm, pixel de 2,22 µm). Distance de travail de 9,3 à 10,4 mm. Sections polies à l'éthanol puis au diamant (DP-A, lubrifiant Yellow), métallisées au carbone. Courant de faisceau non enregistré. Détail par zone dans `data/C12_eds_metadonnees.json`.

`resolution_MnKa_eV` (130) y est la valeur par défaut de HyperSpy, pas une mesure.

## Fichiers

| Fichier | Description |
|---|---|
| `C12_eds.ipynb` | `.bcf` → parquet, cartes, histogramme et figure |
| `fig_eds_c12.py` | Figure et tableau de l'article (`python fig_eds_c12.py`) |
| `metadonnees_bcf.py` | Extrait des `.bcf` les métadonnées et les spectres sommes |
| `data/C12_eds_intensites_nettes.parquet` | Une ligne par pixel |
| `data/C12_eds_metadonnees.json` | Conditions d'acquisition, fenêtres de fond, sha256 des `.bcf` |
| `data/C12_eds_spectres.csv` | Spectre somme de chaque zone |

Colonnes du parquet : `zone`, `row`, `column`, intensités nettes en coups (`C_Ka`, `O_Ka`, `Al_Ka`, `Si_Ka`, `S_Ka`, `Ca_Ka`), `BSE`, `Ca_Ka/Si_Ka`, `pixsize (µm)`.

Dépendances en plus de celles du dashboard : `pyarrow` pour la figure ; `hyperspy`, `exspy`, `scikit-image` et `pillow` pour le notebook.

## Traitement

- **Fond continu** : soustrait par fenêtres fixes pour Al, Si et Ca. Les fenêtres automatiques de HyperSpy dépendent de la liste d'éléments et tombaient sur des pics voisins. C, O et S gardent les fenêtres automatiques.
- **Agglomérats** : Ca et Si lissés (gaussienne, 1 pixel), rapport < 0,5, trous comblés, objets d'au moins 50 pixels. Le reste est compté comme matrice, pores et résine compris.
- **Rapport par zone** : ΣCa/ΣSi, et non la moyenne des rapports par pixel.

| Zone | Matrice, ΣCa/ΣSi [IC 95 %] | Agglomérats, médiane |
|---|---|---|
| Core | 1,39 [1,33–1,44] | 0,11 |
| Mould base | 1,43 [1,35–1,51] | 0,02 |
| Casting face, 4 mm | 1,52 [1,46–1,58] | 0,02 |
| Casting face, 1 mm | 1,53 [1,47–1,59] | 0,13 |

## Limites

- Ce sont des rapports d'**intensités**, pas des rapports atomiques : ils servent à comparer une même phase entre zones.
- Un seul champ par zone. Les intervalles ne décrivent que la variabilité dans le champ.
- Les plus gros agglomérats mesurent environ 200 µm : ces cartes ne permettent pas de conclure sur leur répartition dans le cube, donc sur une ségrégation.
- C Kα inclut la métallisation au carbone : à utiliser seulement pour repérer la résine.
