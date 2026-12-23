# Coupe du cube C12

Profondeur du front de carbonatation mesurée sur une photo de la section, face par face.

![Section de C12](figures/Fig_coupe_C12.png)

## Échantillon

- Cube C12, sorti de l'enceinte le 7 décembre 2026, gardé en sac étanche, coupé et photographié le 15 décembre.
- Durée d'exposition au CO₂ : 153 jours, avec t0 = 7 juillet 2026.
- La coupe contient l'axe Z, horizontal sur la photo : fond du moule (Z = 0) à gauche, face de remplissage (Z = 100 mm) à droite.

## Fichiers

| Fichier | Description |
|---|---|
| `front_carbonatation_section.ipynb` | Photo → redressement → front par face → figure et CSV |
| `front_cube_C12.csv` | Profondeur moyenne et écart-type par face (mm) |
| `data/PXL_20261215_123349412.MP.jpg` | Photo de la section (métadonnées retirées, pixels inchangés) |

Dépendances : `numpy`, `plotly`, `scikit-image`. Le notebook se lance depuis ce dossier.

## Traitement

- **Redressement** : les 4 coins de la face, relevés à la main, sont ramenés à un carré de 100 mm (côté nominal).
- **Front** : par bande de 4 mm sur les 40 mm centraux de chaque face, position de la plus forte chute clair → sombre (moyennes sur 3 mm de part et d'autre).

| Face | Profondeur moyenne (mm) | Écart-type le long de la face (mm) |
|---|---|---|
| Fond du moule (Z = 0) | 19,3 | 1,7 |
| Remplissage (Z = 100 mm) | 20,7 | 0,9 |
| Latérale, haut de la photo | 20,4 | 1,0 |
| Latérale, bas de la photo | 20,5 | 2,0 |

## Limites

- Incertitude d'environ ±1 mm par face : la même mesure sur l'autre moitié donne 20,5 mm au fond et 20,4 mm au remplissage. Les écarts entre faces ne sont pas significatifs.
- Une seule section, à une seule date.
- Front repéré par la couleur, sans phénolphtaléine.
