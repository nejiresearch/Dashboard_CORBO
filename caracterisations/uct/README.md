# Micro-tomographie X du cylindre compagnon 1

Profils de niveau de gris et position du front de carbonatation de 0 à 4 mois, comparés aux profondeurs mesurées sur la [coupe de C12](../coupe/README.md).

![Profils et fronts](figures/Fig_uCT_fronts.png)

## Fichiers

| Fichier | Description |
|---|---|
| `Fig_SX_2312.ipynb` | Volumes → profils → fronts → figure |
| `Letis/Ct_function_26.py` | Fonctions de lecture et de visualisation des volumes |
| `df_xray_mean_c1.parquet` | Profils moyens normalisés, une ligne par tranche et par échéance |
| `df_carbo_front_c1.parquet` | Position du front par échéance |
| `front_cube_C12.csv` | Copie de `../coupe/front_cube_C12.csv` |

Les données restent à la racine du dossier, car le notebook les lit à cet emplacement.

## Volumes µCT

Les volumes `cyl_1_t0_cropped.zarr.zip` à `cyl_1_t4_cropped.zarr.zip` (voxel de 36 µm) ne sont pas dans le dépôt [lien à ajouter]. Le notebook les attend dans `Data/`.

Sans eux, la figure se retrace avec les cellules « Import », « Fonction » et « Points du cube C12 ». Les sections « Chargement », « Calcul des moyennes » et « Chargement pkl » demandent des fichiers absents du dépôt.

Dépendances : `pandas`, `plotly`, `pyarrow` pour la figure ; l'import du notebook demande aussi `zarr` (≥ 3), `dask`, `tifffile`, `tqdm`, `matplotlib`, `k3d`, `ipywidgets` et `pillow`.

## Résultats

- Cylindre : x = 1,91·√t (mm, jours), R² = 0,96, point à l'origine compris.
- Cube C12 à 153 jours : 20,2 mm en moyenne, soit K ≈ 1,64 mm/j^0,5, contre 23,7 mm attendus avec la loi du cylindre.

## Limites

- Un seul cylindre ; échéances prises égales à 30, 60, 90 et 120 jours.
- À 1 mois, le front est à peine au-dessus du seuil de détection.
- Le front est repéré par la densité ici et par la couleur sur la coupe : les deux critères peuvent différer.
