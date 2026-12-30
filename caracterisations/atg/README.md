# ATG du cube C12 : face de remplissage, fond de moule et cœur

Thermogravimétrie d'échantillons prélevés dans C12 en fin d'essai, près de la face de remplissage (haut lors du coulage), près du fond de moule et au cœur du cube. Le cœur, non atteint par le front de carbonatation, sert de témoin. Les pertes de masse sur deux fenêtres de température encadrent le CO₂ fixé par la carbonatation, donc la capacité de fixation N du modèle de retrait (section 4.2 de l'article).

![TG, DTG et écart au cœur](figures/Fig_ATG_C12.png)

## Fichiers

| Fichier | Description |
|---|---|
| `TGA_DFOS1_C12.ipynb` | Fichiers TXT de l'ATG → parquet → figure et bornes de CO₂ |
| `Letis/TGA_functions.py` | Lecture des fichiers TXT (`parse_atg`), DTG par Savitzky-Golay (`compute_dtg`), outils d'intégration |
| `Df_C12_TGA_carbonated.parquet` | Courbes brutes de tous les essais et du creuset vide (`ID`, `Ts [°C]`, `t [s]`, `Poids [mg]`, `DTG_T [mg/°C]`, `Poids ini [mg]`…) |
| `data/C12_atg_co2_bornes.csv` | Pertes de masse directes 300–800 °C et 450–800 °C par essai, en % de m0 et en % de la masse à 1000 °C |
| `figures/Fig_ATG_C12.png` | Figure de l'article (textes en anglais) |

Le parquet reste à la racine du dossier, car le notebook le lit à cet emplacement. Les fichiers TXT bruts (`Corbo_DFOS1_C12_*.txt`, `Corbo_Blanc_1.txt`) ne sont pas dans le dépôt ; le notebook les attend dans `Data/`. Sans eux, la figure et les bornes se retracent à partir du parquet (cellules « Import », « Fonction » et « Graphique »).

Dépendances : `numpy`, `pandas`, `scipy`, `plotly`, `pyarrow` ; `kaleido` pour exporter la figure en image.

## Protocole

- Mettler DSC 3+, creuset en alumine, azote à 20 mL/min ; palier de 20 min à 30 °C puis rampe de 30 à 1050 °C à 10 K/min.
- Échantillons broyés au pilon en agate, sans séchage préalable.
- Dérive du creuset vide (`Blanc`) retirée de chaque courbe.
- Désignation des zones : T (« top », haut lors du coulage) = face de remplissage ; B = fond de moule ; C = cœur.

## Résultats

Perte de masse directe sur la TG, en % de la masse calcinée à 1000 °C (moyenne ± écart-type) :

| Zone | n | 450–800 °C (borne basse) | 300–800 °C (borne haute) |
|---|---|---|---|
| Face de remplissage | 2 | 25,8 ± 0,1 | 29,8 ± 0,1 |
| Fond de moule | 2 | 26,6 ± 2,2 | 30,8 ± 2,6 |
| Cœur | 1 | 4,0 | 6,3 |

En % de la masse initiale m0 : 17,9 et 20,7 % (face de remplissage), 18,3 et 21,1 % (fond de moule).

- Les deux faces ont fixé la même quantité de CO₂, à la dispersion près.
- Les DTG des faces montrent deux pics de carbonates, vers 530 °C (carbonates mal cristallisés) et vers 730 °C (calcite). Le cœur montre un petit pic de portlandite vers 440 °C et des carbonates vers 680 °C.

## Limites

- Les deux fenêtres comprennent aussi de l'eau liée (de l'ordre de 4 à 6 % de la masse calcinée d'après le cœur) : elles surestiment légèrement le CO₂ fixé.
- Échantillons non séchés : les valeurs en % de m0 dépendent de leur teneur en eau ; celles en % de la masse à 1000 °C n'en dépendent pas.
- C1 est écarté : son fichier était en masse relative et sa masse initiale n'est pas sûre. Le cœur ne compte donc qu'un essai pour l'instant.
- Deux essais par face : les écarts-types sont indicatifs. Une troisième série est prévue.
- Profondeur de prélèvement sous chaque face : [à compléter].
- Pour passer à N en mol/m³, il faut la masse volumique de la pâte : [à compléter].
