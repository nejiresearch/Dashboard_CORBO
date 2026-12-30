# Dashboard CORBO — Déformations 3D par carbonatation

Dashboard Streamlit d'analyse des déformations mesurées par fibres optiques dans deux cubes de pâte de ciment bas-pH soumis à la carbonatation (essais **C12** et **C34**).

## Contexte de l'essai

- Deux cubes (C12 et C34) de pâte de ciment bas-pH durcie, de 10 cm de côté : 60 % CEM I 42,5 N et 40 % fumée de silice, E/L = 0,5.
- Les cubes ont été hydratés 6 mois, séchés 4,5 mois (55 % HR, 20 °C), puis carbonatés dans la même enceinte (3 % CO₂, 55 % HR, 20 °C).
- Chaque cube est posé dans un grand bac ouvert, lui-même placé dans l'enceinte.
- Les six faces sont exposées à la carbonatation.

## Instrumentation

- 2 fibres optiques par cube, placées symétriquement par rapport au plan central (z = 5 cm).
- Chaque fibre est enrobée dans le bloc par segments tendus, ce qui donne la déformation dans la direction du segment.
- Les segments **s1, s2, s3** sont orientés selon **z** et appartiennent à l'une des deux fibres. Les autres segments sont dans le plan XY.
- Dans chaque moitié de cube : 3 plans de fibres XY, à **8 mm, 16 mm et 30 mm** de la face Z la plus proche (Z ≈ 8, 16 et 30 mm d'un côté ; Z ≈ 92, 84 et 70 mm de l'autre, d'après les coordonnées des CSV). Ces valeurs sont nominales : les segments orientés selon Y des deux premiers plans sont à 5,5 et 13,5 mm de la face.

### Orientation du cube dans l'enceinte

- Les coordonnées des CSV suivent le repère du plan d'instrumentation et ne sont pas modifiées.
- Dans l'enceinte, l'axe **X est vertical** (X = 0 en haut), **Z est horizontal** (gauche-droite) et Y est la profondeur. Le plan d'interface (Z = 50 mm) est donc vertical.
- **Sens de coulage** : les cubes ont été coulés selon l'axe Z. La face **Z = 0 est le fond du moule**, la face **Z = 100 mm est la face de remplissage**. Les cubes ont ensuite été tournés de 90° pour l'essai, d'où un axe Z horizontal dans l'enceinte.
- Les vues 3D du dashboard (onglets 4, 6, 9 et 10, schémas d'axes) sont tracées dans cette orientation, avec X vertical inversé (0 en haut). Le script exporté de l'onglet 6 aussi.
- Les déformations et les distances aux faces ne changent pas : le cube est symétrique et ses six faces sont exposées.

## Fichiers

| Fichier | Description |
|---|---|
| `dashboard.py` | Application Streamlit (`streamlit run dashboard.py`) avec export de scripts Plotly reproductibles. |
| `data_prep.py` | Préparation des données : axe mesuré, distances aux faces (directe / latérale), temps écoulé depuis t0. |
| `date_filter.py` | Sélection des dates affichées selon un ΔT minimal (linéaire, √t, ln(1+t)). |
| `fiber_ops.py` | Opérations entre fibres (moyenne, somme, médiane, min, max, écart-type, A−B, A+B, A/B…). |
| `script_generator.py` | Génération des scripts Python autonomes exportés (style publication). |
| `fissuration_gaussiennes.py` | Décomposition du résidu (mesure − retrait modèle) en gaussiennes suivies dans le temps : positions, ouvertures, fusion discret → diffus. Voir « Fissuration par décomposition en gaussiennes ». |
| `retrait_3d.py` | Visualisation 3D du retrait modélisé : isosurfaces de ε = −a·α₃D^n sur une grille 24³, curseur de temps (12 images), fibres choisies superposées (mesure, même échelle de couleur). Voir « Retrait 3D dans l'onglet 11 ». |
| `fit_retrait.py` | Fit pseudo-physique du retrait de la matrice (réaction-diffusion couplée du CO₂, ajustement de l'enveloppe basse). Voir ci-dessous. |
| `Plan_FIB_C12_V2.toml`, `Plan_FIB_C34_V1.toml` | Plans de fibres de C12 et C34 (indice, paramètres par fibre). |
| `data/profils_3d_C12.csv`, `data/profils_3d_C34.csv` | Données de mesure (voir ci-dessous). |
| [`caracterisations/`](caracterisations/README.md) | Analyses complémentaires (MEB-EDS, ATG, µCT…), un dossier par technique. Non lues par le dashboard. |

## Format des CSV de données

| Colonne | Description |
|---|---|
| `segment` | Segment d'appartenance |
| `profil` | Nom du fichier d'origine |
| `id` | Identifiant |
| `x_fibre_m` | Position le long de la fibre (m) |
| `X_m`, `Y_m`, `Z_m` | Coordonnées spatiales (m) |
| `valeur_microdefs` | Microdéformation (µε) |

## Lancement

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

## **Discussion des données à négliger**

Cette section sert à décider quelles données sont conservées pour l'étude des déformations.

### C12 : asymétrie entre les deux moitiés (Z)

Observations (microdéformations médianes, essai de 113 jours) :

| Zone (segments Z s1 et s3) | C12 | C34 (s3) |
|---|---|---|
| Z ≈ 5-25 mm | −5100 à −5500 µε | −4700 µε |
| Z ≈ 40-60 mm (cœur) | −1200 µε | −1100 µε |
| Z ≈ 75-95 mm | −600 à −1800 µε | −3600 µε |

- Z est **horizontal** (voir Orientation) : l'asymétrie est gauche-droite dans l'enceinte. Elle suit en revanche le sens de coulage : côté Z faible = fond du moule, côté Z fort = face de remplissage.
- Dans C12, le côté fond se contracte jusqu'à environ −6000 µε, tandis que le côté remplissage se contracte très peu près de la face.
- C34 présente la même anomalie, en moins épais : après 120 jours, côté remplissage, la médiane à 8 mm reste proche de zéro (+300 µε dans C12, −140 µε dans C34), et celle à 16 mm est de −730 µε dans C12 et −1830 µε dans C34, contre −2700 et −2400 µε côté fond.
- Les deux cubes ont donc une **couche peu réactive sous la face de remplissage**, plus épaisse dans C12.
- Ce n'est pas un artefact de fibre : s1 et s3 sont sur la même fibre V2 et montrent les deux comportements.
- Segments du côté remplissage de C12 (fibre V2, Z > 50 mm) : s4 à s12.
  - s6 à s12 (Z ≥ 84 mm) se contractent peu : de +460 à −1300 µε, et s10, s11 et s12 sont proches de 0.
  - s4 et s5 (Z = 70 mm, plan à 30 mm de la face Z = 100 mm) se comportent comme leurs homologues symétriques s22 et s23 (Z = 30 mm) : corrélation de 0,97 à 0,99 sur toute la durée, et −890 à −1970 µε contre −1060 à −1220 µε. Le comportement de C34 aux mêmes positions est cohérent (environ −1000 µε).
- Le côté fond de C12 (fibre V1, Z < 50 mm, segments s14 à s23) se comporte comme C34 aux mêmes profondeurs.

Cause à déterminer. L'hypothèse initiale (fond du bac peu accessible au CO₂) ne tient plus, car l'asymétrie est selon Z (horizontal).

#### Hypothèses en cours

La couche peu réactive est du côté du **remplissage**, pas du fond du moule.

- Le matériau est un mélange de fumée de silice et de clinker, visant une hydratation de type bas-pH : surtout des C-S-H, de l'ettringite, de la fumée de silice résiduelle et peu de portlandite (≈ 2,5 % par DRX).
- **Hypothèse initiale, peu compatible avec le sens de coulage** : une sédimentation du clinker enrichirait le fond du moule en portlandite et y réduirait le retrait. Or le fond (Z = 0) se contracte normalement.
- **Hypothèse compatible avec le sens de coulage** : une couche enrichie en fumée de silice non réagie sous la face de remplissage. La silice résiduelle ne se carbonate pas et atténue le retrait.
- **Autre piste** : une barrière de transport (peau dense) sous la face de remplissage, qui ralentirait aussi le séchage. À tester en comparant les déformations de séchage des deux côtés.

Premiers résultats MEB-EDS sur C12 ([`caracterisations/eds`](caracterisations/eds/README.md)) :
- Le rapport d'intensités Ca/Si de la matrice est comparable au fond et à 4 mm de la face de remplissage (7 % d'écart, intervalles qui se recouvrent), et celui des agglomérats de silice est semblable.
- Un seul champ d'environ 0,6 × 0,4 mm par zone : ces cartes ne permettent pas de conclure sur la répartition de la silice, ni pour ni contre une ségrégation.

Point de prudence : l'écart n'apparaît qu'à Z ≥ 84 mm. Les segments s4 et s5 (Z = 70 mm) se comportent comme s22 et s23. Il s'agit donc d'une couche mince, pas d'un gradient sur toute la hauteur.

À vérifier :
- Répartition de la silice à l'échelle de la section (mosaïque BSE, micro-fluorescence X).
- ATG ou DRX (portlandite) sur des tranches prises près de Z = 0 et de Z = 100 mm, ainsi que porosimétrie.

À vérifier : la profondeur carbonatée par face (phénolphtaléine après découpe), pour chacune des six faces.

Décision proposée :
- **À écarter** de l'analyse de carbonatation homogène : C12 s6 à s12.
- **À conserver** : C12 s4 et s5, C12 s1 à s3 (en précisant la zone), C12 s14 à s23, et tous les segments de C34.
- Ne pas supprimer s6 à s12 des fichiers : les garder en groupe séparé « zone peu carbonatée ».

### C34 : segments absents et bruit

- Les fibres ont été coupées à deux endroits. Seuls s1 à s5 et s14 à s19 existent (s6 à s13 et s20 à s23 sont absents).
- s1 s'arrête vers √t ≈ 7,3 j^½ ; s5 n'a que 68 points par profil (106 pour C12).
- Le signal est plus bruité, avec des paliers brusques (s16, s17, s19). Il faut lisser avant d'interpréter les écarts avec C12.

## Fit du retrait de carbonatation (`fit_retrait.py`)

```bash
python fit_retrait.py --plot fit_C12.png
```

- Modèle (réaction-diffusion couplée) : le CO₂ diffuse depuis les six faces avec un D_e **fixé** (littérature : 2·10⁻⁷ à 7·10⁻⁷ m²/s, option `--de`) et est consommé par la réaction. Degré de carbonatation α (cinétique d'ordre 1, constante k), retrait ε = −a·α^n, capacité de fixation N (mol CO₂/m³). Résolution 1D en demi-dalle puis combinaison 3D approchée α = 1 − Π(1 − α_i).
- **Couplage F(w) piloté par les données** (alternative au dommage en α, `--couplage` en ligne de commande ; case « Diffusion du CO₂ » de l'onglet 11) : D_eff(t) = D_e·(1 + c·(w(t)/100 µm)^p), w(t) = somme des ouvertures estimée sur les mesures (intégrale de l'écart mesure − retrait sur chaque fibre, moyenne des fibres, rendue croissante), facteur uniforme en x. `theta = (N, k, a, n, c, p)` (`PARAM_NOMS_FW`, bornes `BORNES_FW`). `alpha_1d(..., mult_t=)`, `modele(theta, g, De, couplage=(dates, w))`, `ouverture_donnees` (w(t)), `ajuster_couplage` (point fixe retrait → w → ajustement, ≈ 15–30 s) ; `couplage` est transmis à `donnees_segment`, `retrait_3d` et au générateur de scripts (variables `COUPLAGE_FW` / `COUPLAGE`). Résultat C12 : c ≈ 0,009, p à la borne (4), facteur final ≈ 1,07, RMSE inchangé (1049 µε) : les données n'indiquent pas d'accélération de la diffusion par la fissuration ; le choix par défaut reste le dommage en α.
- **Endommagement** : D_eff(x,t) = D_e·(1 + β·max(0, α − α_crit)^m) (vecteur de taille NX recalculé à chaque pas, `alpha_1d(N, k, De, beta, alpha_crit, m)`), pour que la fissuration accélère la diffusion du CO₂. m est fixé (`M_DOMMAGE` = 2). Paramètres ajustés : `theta = (N, k, a, n, β, α_crit)` ; N, k, β et α_crit sont optimisés en espace logarithmique. `modele` accepte aussi un `theta` à 4 valeurs (β = 0, sans dommage). N est borné à 5 000–25 000 mol/m³ (calcite pure ≈ 27 100 mol/m³ ; à D_e fixé, N/D_e est identifiable, donc cette plage suppose D_e ≈ 3,7·10⁻⁷ m²/s). L'ajustement affiche un compteur (départ, évaluations, temps écoulé). Test sur C12 (enveloppe basse) : α_crit va à sa borne haute (≈ 0,99), ce qui rend le dommage inactif ; β n'est alors pas identifiable (≈ 10⁻³ lors d'un premier essai, ≈ 420 lors d'un essai ultérieur, pour le même RMSE de 1047–1048 µε). Le dommage n'améliore pas l'ajustement actuel ; le défaut des scripts reste β = 0. Durée de l'ajustement à 6 paramètres : de l'ordre de 10 s à 1 min selon la machine.
- **Durée simulée** : le modèle est intégré de 0 jusqu'à une durée `TMAX`. Par défaut (`TMAX = None`), elle est **automatique** : la dernière date des données évaluées, arrondie au pas de temps (0,25 j). Elle peut être **imposée** : option `--tmax JOURS` de `fit_retrait.py`, `fissuration_gaussiennes.py` et `fissuration_cisaillement.py`, argument `tmax` de `modele`, des fonctions d'ajustement et de `donnees_segment`, champ « Durée simulée du retrait » de l'onglet 11 (0 = automatique). Une durée plus courte que les données fige le retrait au-delà (avertissement) ; le résultat aux dates déjà couvertes ne dépend pas de la durée. Elle était auparavant fixée à 114 j, ce qui figeait le retrait des mesures plus tardives (jusqu'à 120,5 j depuis la mise à jour des données du 19/11/2026).
- **Ajustement partiel** (`ajuster_partiel`, `ajuster_couplage_partiel`) : on choisit les paramètres libres parmi (N, k, a, n, β, α_crit, D_e) — (N, k, a, n, c, p, D_e) en couplage F(w) — et les autres restent fixés à des valeurs données. D_e peut être libre (optimisé en espace logarithmique, bornes 10⁻⁸ à 10⁻⁵ m²/s), mais pas en même temps que N : seul leur rapport est identifiable, et la fonction refuse ce cas. `ajuster` et `ajuster_couplage` restent l'ajustement complet habituel (6 paramètres libres, D_e fixé), avec les mêmes résultats qu'avant. Exemple sur C12 : avec N fixé à 20 000 mol/m³ et D_e libre, D_e ≈ 3,2·10⁻⁷ m²/s, soit le même rapport N/D_e et le même RMSE (1048 µε).
- Seul le rapport N/D_e est identifiable : N est proportionnel à D_e (D_e = 3,7·10⁻⁷ → N ≈ 23 300 ; 2·10⁻⁷ → 12 600 ; 7·10⁻⁷ → 44 000 mol/m³). Une mesure de N (ATG) fixe donc D_e.
- La déformation mesurée est la somme du retrait de la matrice et de l'ouverture de fissures (≥ 0). On ajuste l'enveloppe basse, avec un poids de 0,1 sur les résidus où la mesure est au-dessus du modèle (fissures).
- Les segments C12 s6 à s12 sont exclus. Les points hors du cube sont ignorés.
- Résultat sur C12 : k ≈ 0,039 j⁻¹, a ≈ 5980 µε, n ≈ 1,07. Validation sur C34 avec les mêmes paramètres : RMSE sous l'enveloppe 956 µε (1048 µε sur C12).
- Limites : les creux à −8000 µε près des faces et les pics de fissuration ne sont pas modélisés ; la combinaison 3D est approchée.

## Fissuration : démarche envisagée (à reprendre)

> **Jauge OBR : 2 mm, recouvrement 50 % (pas de 1 mm).** Le code utilise cette jauge (`JAUGE_MM` = 2, `S_MIN` = 2/√12 ≈ 0,58 mm). Une partie des chiffres ci-dessous date d'une jauge supposée de 5 mm : chaque résultat porte la mention **[jauge 5 mm]** ou **[jauge 2 mm]**. Les résultats [jauge 5 mm] ne sont pas recalculés ; ils restent indicatifs.

### Jauge : ce qu'elle change et ce qui reste robuste

- **Pas d'échantillonnage et résolution** : un point tous les 1 mm, mais chaque point est une moyenne sur 2 mm. Les points voisins partagent la moitié de leur fenêtre : leurs bruits sont corrélés.
- **Où la jauge intervient** : largeur minimale d'une gaussienne (σ_min = Lg/√12, soit 1,44 mm à 5 mm et 0,58 mm à 2 mm), borne du shear lag (λ ≤ 5/Lg, soit 1000 m⁻¹ à 5 mm et 2500 m⁻¹ à 2 mm), et forme du noyau (moyenné sur la jauge). Le fit du retrait (`fit_retrait.py`) n'utilise pas la jauge ; seul le résidu en dépend.
- **Comparaison 5 mm → 2 mm** (s14 de C12 et de C34, échéances ≥ 28 j, 1 sur 3) :

| Grandeur | Jauge 5 mm → 2 mm |
|---|---|
| Σw gaussiennes | 274 → 270 µm (C12), 285 → 285 µm (C34) |
| Σw shear lag | 313 → 307 µm (C12), 336 → 328 µm (C34) |
| RMSE gaussiennes | 900 → 809 µε (C12) |
| RMSE shear lag | 1437 → 1142 µε (C12), 1150 → 1006 µε (C34) |
| Nombre de fissures (C12) | 11 → 13 (gaussiennes), 7 → 11 (shear lag) |
| λ médian du shear lag (C12) | 1000 → 2460 m⁻¹ (borne : 1000 → 2500 m⁻¹) |

- **Σw est robuste vis-à-vis de la jauge** (moins de 3 % d'écart) : l'aire d'un pic moyenné reste égale à l'ouverture. Σw n'est pas pour autant une valeur absolue : sur C12 s14 elle varie d'environ 10 % selon la méthode (≈ 270 µm en gaussiennes, ≈ 300 µm en shear lag) et selon la régularisation (≈ 245 µm sans, ≈ 270 µm avec, essais à 5 mm), et elle dépend directement du retrait ajusté en enveloppe basse, puisque c'est l'intégrale du résidu.
- **Le nombre, la position et la largeur des fissures ne sont pas robustes** : le nombre passe de 7 à 11 en changeant seulement la jauge, et il dépend aussi des seuils (gain de SSE minimal, proéminence, distance minimale entre centres). Ne pas en déduire une densité ou un espacement de fissures.
- **λ colle toujours à sa borne**, simplement relevée de 1000 à 2500 m⁻¹. Sur C12 s14 **[jauge 2 mm]** (`--multi`, 28 → 113 j, dernière échéance) : λ médian 2495 m⁻¹, 6 fissures sur 11 à la borne, qui portent 42 % de Σw ; les 5 autres vont de 237 à 2241 m⁻¹. Pour les fissures à la borne, 1/λ = 0,4 mm est sous la résolution et c'est le cœur `a` qui prend la largeur (jusqu'à 10,6 mm pour un maximum de 12) : le noyau dégénère en triangle. λ n'est donc pas identifiable à 2 mm non plus.
- **La baisse du RMSE ne valide pas le modèle** : elle est attendue avec plus de fissures libres. Le RMSE reste à 800–1100 µε, très au-dessus du bruit instrumental (≈ 25–40 µε), car l'erreur du modèle de retrait domine.

État : réflexion, premier essai exploratoire (niveau 1) puis décomposition en gaussiennes implémentée dans `fissuration_gaussiennes.py` (voir plus bas).

### Principe
La fibre mesure la déformation moyenne sur une jauge Lg : matrice (retrait) + ouverture de fissures. Une fissure de largeur w donne ε_fiss ≈ w/Lg (+4000 µε sur 2 mm ≈ 8 µm). Le résidu r = ε_mesuré − ε_matrice(modèle couplé) est donc un indicateur de fissuration.

### Trois niveaux
1. **Indicateur de fissuration** (essai fait) : position des pics, ouverture cumulée Σw = Σ(excès)·Lg, nombre de pics, par segment et par date.
2. **Endommagement phénoménologique** D(x,t) ∈ [0,1], piloté par la traction due au retrait gêné (σ_t ≈ E·(ε_cœur − ε_peau)/(1−ν) > f_t), qui réduit le retrait et ajoute l'ouverture. Calage de 2–3 paramètres (f_t, loi d'évolution) sur le niveau 1.
3. **Fissuration explicite** (EF, endommagement ou zones cohésives) : en dernier, vu la densité de fissures.

### Premier essai (niveau 1, tous les segments retenus) [seuil simple, sans noyau de jauge]
Résidu moins une base locale (quantile 20 % sur 30 mm), seuil 3σ avec σ ≥ 100 µε, jauge supposée Lg = 2 mm, 40 dates.

Résultats exploitables :
- Ouverture cumulée par paliers : forte entre ~10 et 40 j, puis stabilisation vers 50–60 j (cohérent avec le phasage diffusif → fissuration).
- Fibres proches de la peau, selon X et Y (C12 s15, s16, s17 ; C34 s16, s17, s19) : ~2000–2500 µm/mm cumulé. Segments Z (s1–s3) et centraux (s4, s20–s23) : ~650 µm/mm.
- Même classement entre C12 et C34.

Limites :
- Fraction fissurée trop élevée (50–75 %) : le seuil capte du bruit et l'erreur du modèle.
- Date d'apparition ≈ 5 j partout : artefact, aucune conclusion sur le phasage.
- Valeurs absolues de Σw indicatives (dépendent de Lg), certaines courbes décroissent (bruit ou relaxation ?).

### À faire
1. Estimer le bruit sur une zone ou une fibre sans fissure (donnée expérimentale) pour fixer le seuil.
2. Détecter des pics (largeur, proéminence) plutôt qu'un simple dépassement.
3. Utiliser toutes les dates (au lieu de 40) pour la cinétique.
4. Corriger l'axe de position des cartes (position le long de la fibre ≠ X).
5. Étendre au phasage (apparition près de la face ou du front), puis au niveau 2 (endommagement).
6. Considérer les fissures obliques ou parallèles à la fibre (non vues) avec les trois directions de fibres.

### Fissuration par décomposition en gaussiennes (`fissuration_gaussiennes.py`)

```bash
python fissuration_gaussiennes.py --cube C12 --segment s14 --plot s14.png --csv s14.csv
```
Options : `--t0` (première échéance, 28 j par défaut), `--theta N k a n [β α_crit]` et `--de` (retrait), `--refit` (ré-ajuste le retrait sur le cube, 10 s à 1 min selon la machine). Durée : ~10 s par segment.

**Pourquoi des gaussiennes.** La fibre OBR moyenne la déformation sur une jauge de 2 mm (recouvrement 50 %, pas de 1 mm ; bruit corrélé entre points voisins) : une fissure de largeur w apparaît comme un pic étalé, pas comme un point. L'**aire** du pic reste égale à l'ouverture, w = ∫ε dx, indépendamment de la jauge. On modélise donc le résidu r(x,t) = ε_mesuré − ε_retrait par

r(x,t) ≈ Σᵢ Aᵢ(t) · exp(−(x − cᵢ)² / 2σᵢ(t)²),  Aᵢ ≥ 0,  wᵢ = Aᵢ·σᵢ·√(2π)  (w en µm si A en µε et σ en mm : facteur 10⁻³).

Chaque gaussienne a un **centre cᵢ constant** dans le temps (une fissure ne se déplace pas) ; seuls Aᵢ et σᵢ évoluent. Une gaussienne n'est **jamais supprimée** une fois créée.

**Algorithme** (défaut : ordre **inverse**, sans fusion)
1. *Dernière échéance (113 j)* : le signal est le mieux résolu. Ajout glouton de gaussiennes (σ de 0,58 à 25 mm, jauge/√12 minimum), centres libres ; on ajoute une gaussienne si elle réduit le SSE d'au moins 4 % (amplitude ≥ 500 µε, distance ≥ 2 mm aux autres).
2. *Échéances précédentes (à rebours)* : centres figés, Aᵢ ≥ 0 et σᵢ réajustés. Une gaussienne non encore apparue a Aᵢ ≈ 0 : sa date d'apparition se lit sur wᵢ(t). Aucune gaussienne n'est supprimée ni fusionnée.
3. *Fissuration diffuse a posteriori* : `groupes()` regroupe les gaussiennes dont les centres sont distants de ≤ 8 mm (`GROUPE_MM`) et donne Σw par groupe. Le « diffus » est une propriété calculée après coup, pas un résultat de l'ajustement.

4. *Régularisation temporelle (option D, défaut)* : ajustement **global** de toutes les échéances en une seule fois, à partir du suivi à rebours. Paramètres : centres cᵢ communs (±4 mm autour des valeurs initiales, dans la fibre), ouvertures wᵢ(t) **non décroissantes** (somme cumulée d'incréments ≥ 0, Aᵢ = wᵢ/(σᵢ√(2π))) et σᵢ(t) lisses (pénalité λ·Δσᵢ, `LAMBDA_SIGMA` = 400). Le nombre de gaussiennes reste celui de la dernière échéance. Désactivable avec `--sans-regul`. Durée : ~30 s par segment.

Options : `--avant` (ancien ordre chronologique, centres déterminés à t0) et `--fusion` (fusion de deux voisines si le SSE augmente de moins de `MERGE_TOL` = 3 %). Ces options sont déconseillées : le critère de fusion est global et le SSE total est dominé par l'erreur résiduelle, donc des pics nettement séparés (ex. s14, X ≈ 50 et 60 mm) étaient fusionnés trop facilement, et les centres déterminés à 28 j (signal faible) étaient mal placés.

Paramètres (constantes en tête de script) : `S_MIN`, `S_MAX` (25 mm), `ADD_GAIN`, `A_MIN`, `GROUPE_MM`, `MERGE_TOL`, `LAMBDA_SIGMA`.

**Résultat [jauge 5 mm] (C12 s14, 28 → 113 j, ordre inverse).** 11 gaussiennes suivies, centres stables à X ≈ 7, 23, 32, 42, 51, 58, 68, 81, 86 et 100 mm. Les pics voisins à X ≈ 42, 51, 58 et 68 mm restent séparés à toutes les dates. Σw ≈ 187 µm à 29 j, ≈ 233 µm à 52 j, ≈ 245 µm à 100–113 j. Dernier état : groupe central X = 51–68 mm ≈ 145 µm, pic isolé à 42 mm ≈ 54 µm. RMSE de 890 µε (29 j) à 950 µε (50 j) puis ≈ 930 µε : moins bonne aux premières dates qu'avec l'ordre chronologique (550 µε à 29 j), car le nombre de gaussiennes est fixé par la dernière échéance.

**Effet de la régularisation [jauge 5 mm] (s14).** wᵢ(t) croît puis se stabilise, σᵢ(t) varie lentement (plus de sauts), les pics à X ≈ 42, 51 et 58 mm restent séparés (≈ 54 µm à 42 mm). Σw ≈ 154 µm à 29 j, ≈ 240 µm à 54 j, ≈ 270 µm vers 90 j puis stable. RMSE à 29 j ≈ 886 µε, équivalent à l'ordre inverse seul (890) : le gain obtenu en ne contraignant que Aᵢ (791 µε) disparaît quand on contraint wᵢ. Σw est plus élevé (≈ 270 µm) que sans régularisation (≈ 245 µm).

**Résultat [jauge 2 mm] (C12 s14, échéances de 28 à 113 j parmi les 40 dates retenues, ordre inverse, régularisation).** 13 gaussiennes. Groupes à la dernière échéance : X = 7–11 mm (2 gaussiennes, 21 µm), 23–32 mm (3, 22 µm), 42 mm (1, 54 µm), 51–69 mm (4, 145 µm), 81–86 mm (2, 26 µm), 100 mm (1, 4 µm) ; Σw ≈ 270 µm. À 28,7 j : Σw ≈ 143 µm, RMSE ≈ 820 µε. Le groupe central (≈ 145 µm) et le pic isolé à 42 mm (≈ 54 µm) sont inchangés par rapport à la jauge de 5 mm. Aucun wᵢ(t) ne décroît.

**Limites et points ouverts**
- Les premières dates sont moins bien ajustées (centres issus de la dernière échéance, pas d'ajout à rebours) ; une fissure absente à 113 j mais présente plus tôt ne serait pas vue. Une gaussienne peut aussi être trop large à une échéance tardive pour en représenter plusieurs plus tôt (ex. zone X ≈ 10 mm de s14 : une seule gaussienne là où deux ou trois pourraient être distinguées).
- [jauge 5 mm] Quelques wᵢ(t) baissaient encore légèrement après ~90 j malgré la contrainte (cause non investiguée) ; ce n'est plus observé sur C12 s14 à 2 mm.
- Le partage de w entre gaussiennes qui se chevauchent est incertain ; seul Σw est robuste. Les pics plus étroits que la jauge ont un σ mal contraint (seule l'aire est fiable).
- [jauge 5 mm pour le test de signification] Le seuil de détection n'est pas relié à un bruit estimé : l'erreur du modèle de retrait (centaines de µε, creux près des faces non captés) domine le bruit instrumental (≈ 25–40 µε avant 1,5 j). Un bruit estimé sur les dates tardives intègre déjà la fissuration (MAD des résidus : 17 µε à 0,8 j, 130 µε à 5 j). Un test de signification par pic (w/σ_w via le jacobien) rejette alors tous les pics discrets de s14 : seule la composante diffuse (σ 5–25 mm, ≈ 230 µm) est statistiquement robuste.
- Borner σ à la résolution ne convient pas : cela fragmente artificiellement une fissuration diffuse.

**Suite envisagée** : autoriser des ajouts à rebours (option `ajout_arriere`, notamment zone X ≈ 10 mm), généraliser à tous les segments et cartographier Σw.

### Onglet « 1️⃣1️⃣ Fissuration » du dashboard

`onglet_fissuration.py` lance `fissuration_gaussiennes.py` depuis le dashboard. Deux modes : **Retrait seul** (mesure vs modèle, écart moyen et part de mesure au-dessus du retrait, pour valider le modèle) et **Retrait + fissuration**. Rien n'est calculé avant le clic sur **Lancer le calcul** : on choisit d'abord les segments et les échéances (≥ 28 j), la régularisation, le retrait (fit C12 par défaut ou ré-ajustement) et D_e. Avec « Ré-ajuster le retrait », une ligne de cases « Paramètres libres du retrait » (N, k, a, n, β, α_crit, D_e ; c et p à la place de β et α_crit en couplage F(w)) indique les paramètres ajustés ; les autres restent aux valeurs imposées (« Paramètres avancés » et champ D_e). Par défaut, tout est libre sauf D_e (ajustement habituel). Libérer N et D_e ensemble est refusé (seul N/D_e est identifiable). En couplage F(w), le retrait est toujours ajusté et les cases s'appliquent donc toujours ; c et p imposés se règlent dans « Paramètres avancés ». Un D_e ajusté est repris pour toute la suite (fissuration, retrait 3D, script exporté). Le champ « Durée simulée du retrait » (Paramètres avancés ; 0 = automatique, défaut) fixe la durée d'intégration du modèle ; la durée utilisée est affichée sous les paramètres, avec un avertissement si elle est plus courte que les données. Les données allégées et chaque résultat (cube, segment, échéances, paramètres) sont mis en cache ; le temps affiché est une estimation (~1 s par segment et par échéance). Pendant le calcul, une barre affiche l'avancement (segment, phase), le temps écoulé et le temps restant estimé (rappel `progression` de `analyser` / `analyser_segment`, absent des résultats en cache). Un choix « Diffusion du CO₂ » propose le dommage en α (défaut) ou le couplage F(w) piloté par les données (courbe de w(t) et de D_eff/D_e affichée ; θ = (N, k, a, n, c, p) alors toujours ajusté, les valeurs manuelles servant de point de départ pour w). Un panneau « Paramètres avancés » permet de modifier N, k, a, n, β, α_crit (retrait) ; après le calcul, les six valeurs de θ et D_e s'affichent en `st.metric`, chacune avec la mention « ajusté » ou « imposé » et les constantes de fissuration (σ min/max, gain d'ajout, amplitude min, distance min, mobilité des centres, nombre max, λ de lissage de σ, écart de regroupement) ; ils entrent dans la clé du cache. L'onglet utilise les CSV du dépôt (pas le fichier chargé manuellement) et fournit la figure, les groupes de gaussiennes, Σw(t) et un export CSV par segment.

**Mise à jour de l'onglet.** Les segments se choisissent par plan (8, 16, 30 mm, axe Z traversant) et orientation (εxx, εyy, εzz), avec des cases « Tous », comme dans l'onglet 10, et la position des segments choisis s'affiche sur le cube 3D. Toutes les figures sont en Plotly (`figure_profil`, `figure_ouvertures`, `figure_suivi` dans `fissuration_gaussiennes.py`). Un encadré « Théorie du modèle » résume le retrait, la décomposition en gaussiennes (w = Aσ√(2π)) et l'algorithme. L'expander « Script Python reproductible » donne un script pour notebook (`script_generator.gen_fissuration`) : il embarque `fit_retrait.py`, `fissuration_gaussiennes.py` et `retrait_3d.py` (les scripts exportés affichent aussi le retrait 3D) et ne nécessite que le CSV. Correction d'un bug d'affichage : le retrait tracé était faux sur les fibres parcourues de 100 à 0 mm (`np.interp` sur abscisses décroissantes) ; les ajustements et les chiffres n'étaient pas touchés. Le paramètre `SEUIL_RMSE` (pic candidat si > k × RMSE courant ; 0 = désactivé) est modifiable.

**Date de calage, plage temporelle et surface 3D.** Toutes les échéances sont disponibles (plus de limite à 28 j ; le retrait reste peu fiable avant ~28 j). La **date de calage** (curseur, défaut = dernière échéance) est la date où les gaussiennes sont ajoutées (nombre et positions) ; le suivi va ensuite vers les dates antérieures (à rebours) puis postérieures (centres figés, sans nouvelle gaussienne). En ligne de commande : `--t-calage`. Une case par segment affiche la **surface 3D** (`figure_surface`) : X = temps, Y = position, Z = ouverture w (µm) de chaque fissure (une courbe par fissure à sa position, tige verticale à la dernière date ; au plus 60 dates). Ce n'est plus une déformation linéique en µm/mm : la déformation n'est pas une ouverture. Même tracé pour la méthode exponentielle. L'encadré « Théorie du modèle » détaille maintenant le retrait (diffusion-réaction, cinétique, loi, ajustement de l'enveloppe basse) et la fissuration (jauge, ouverture, algorithme, régularisation, limites).

### Retrait 3D dans l'onglet 11

Case « Afficher le retrait modélisé en 3D » (`retrait_3d.figure_retrait_3d`) : champ ε(t, x, y, z) évalué avec `alpha_1d` + `alpha_3d` (inchangés, β et α_crit inclus) sur une grille de 24 points par axe, 4 isosurfaces (10 % à 90 % du retrait maximal), 12 dates au plus, curseur de temps (sans bouton Play). Seules les valeurs sont renvoyées d'une image à l'autre (grille commune), ce qui donne ≈ 2,5 Mo. Les fibres des segments choisis sont superposées (points colorés par la mesure à la date la plus proche, même échelle). C'est le retrait de la matrice modélisé, sans fissures : l'écart avec la mesure en est un indicateur. Aucun couplage retrait → fissure → diffusion n'est implémenté.

### Fissures en 3D dans l'onglet 11

Case « Afficher les fissures en 3D » (`retrait_3d.figure_fissures_3d`), disponible après un calcul « Retrait + fissuration » (gaussiennes ou shear lag) : un point par fissure détectée, placé à sa position sur la fibre, taille et couleur selon l'ouverture w (µm), symbole selon l'orientation de la fibre (● X, ■ Y, ◆ Z), curseur de temps (30 dates au plus, dernière date affichée au départ). Rien n'est interpolé entre les fibres, et une fibre ne voit que les fissures qui la traversent ; pour couvrir le cube, cocher tous les segments (cases « Tous »). Les ouvertures inférieures à 0,5 µm (`W_MIN_AFFICHE`) ne sont pas tracées. La figure est aussi produite par les scripts exportés.

### Performance du dashboard

- Les filtres de la barre latérale sont dans un formulaire : rien n'est recalculé avant **✅ Appliquer les filtres**.
- Un seul onglet est calculé à la fois (sélecteur d'onglets ; `st.tabs` exécutait les 11 onglets à chaque interaction), avec un message « Calcul en cours… ».
- Le CSV est lu une fois (`st.cache_resource`, DataFrame partagé sans copie) et les dates sont lues sur les profils uniques (lecture ~2 s → ~0,5 s) ; les données ne sont ni échantillonnées ni arrondies.

### Onglet 11 : deux méthodes de décomposition

L'onglet 11 propose un choix **Gaussiennes** (`fissuration_gaussiennes.py`) ou **Exponentielle / shear lag** (`fissuration_cisaillement.py`). Un encadré « Théorie » (4 onglets : retrait commun, gaussiennes, exponentielle, comparaison) décrit chaque modèle et liste tous les paramètres modifiables avec leur aide (`theorie_fissuration.py`, specs dans `onglet_fissuration.py`). Méthode exponentielle : multi-échéances, glouton, fond, signe, plancher, preset, λ global (libre / auto / imposé), fissures forcées / interdites, largeur max, marge de bord, etc. Point d'entrée programmatique : `fissuration_cisaillement.analyser_segment(h, dates, preset, ...)` ; le script exporté (`script_generator.gen_fissuration_exp`) est autonome (il embarque aussi `retrait_3d.py`). Le shear lag coûte ~2,5 s par échéance et par segment.

### Fissuration par shear lag (`fissuration_cisaillement.py`)

Variante du script gaussiennes avec le noyau physique d'une fissure, ε(x) = (w·λ/2)·exp(−λ|x−c|) (aire = w), moyenné analytiquement sur la jauge de 2 mm. Même résidu (mesure − retrait), mêmes étapes (centres issus de la dernière échéance, suivi à rebours), puis ajustement global avec wᵢ(t) non décroissant (somme cumulée d'incréments ≥ 0), λᵢ(t) lissé et centres communs. Option `--positif` : n'ajuste que la part du résidu au-dessus du retrait.

```bash
python fissuration_cisaillement.py --cube C12 --segment s14 --plot s14_sl.png --csv s14_sl.csv
```
**Version « OBRstudio » (noyau exponentiel-triangulaire à cœur `a`)** : détection par proéminence (`--prom-facteur`, défaut 2×bruit), fond `b(t)` **figé à 0 par défaut** (mesure = retrait + fissures ; `--avec-fond` pour l'ajuster, ce qui absorbe l'erreur du retrait), λ constant par fissure, cœur `a` non décroissant (`--a-max 0` = exponentiel pur), pondération asymétrique (`--w-neg`, défaut 0,3 ; 1 = symétrique), signe `+` par défaut, presets câble (`--preset`), fissures forcées/interdites. **[jauge 5 mm]** Sur C12 s14 (113 j) : 6 fissures, RMSE ≈ 1280 µε, Σw ≈ 320 µm (aires : 298 µm) ; `--a-max 0` : 1390 µε ; chiffres obtenus avec le fond ajusté ; sans fond : 1450 µε ; `--w-neg 1` : 7 fissures, 1030 µε. λ reste mal identifié (souvent à la borne de 1000 m⁻¹).

**Détection multi-échéances (`--multi`)** : `find_peaks` sur toutes les échéances (proéminence `--prom-multi`, défaut 1,5×bruit de la date), pics reliés en trajectoires (±3 mm), validées si durée ≥ `--duree-min` (10 j) ou présentes aux deux dernières échéances ; les centres validés initialisent l'ajustement global. **[jauge 5 mm]** Sur s14 : 9 trajectoires validées (X = 8, 22, 31, 43, 52, 62, 81, 84 mm…). `--largeur-max 10` est actif par défaut avec `--multi` (modifiable, `0` = aucune limite) : sans cela, une fissure fantôme en fin de fibre (1/λ ≈ 20–60 mm) absorbe la pente du fond (Σw ≈ 740 µm contre 300 aires). Avec : 8 fissures, RMSE 1237 µε (1016 µε avec `--w-neg 1`), Σw ≈ 340 µm (aires 297).

Avec `--multi`, le complément glouton est désactivé (redondant, lent, ajoute des fissures de bord ; `--glouton` pour le réactiver). La jacobienne de l'ajustement global est calculée sur (w, a) directs puis composée avec la somme cumulée : ~5× plus rapide (s14 : ≈ 1 min au lieu de 5). **[jauge 5 mm]** Sur s15 : 9 fissures, RMSE 1134 µε, Σw 595 µm (aires 415) ; une fissure de bord à X=0 mm (w=143 µm, aires 12 µm) est suspecte (effet de bord) : `--interdites 0` pour l'exclure.

`--marge-bord <mm>` (défaut 0 = désactivée ; ne concerne que les fissures, jamais le fit du retrait) exclut les candidats et borne les centres ajustés à cette distance des extrémités de la fibre. **[jauge 5 mm]** Sur s15, la fissure large (1/λ = 10 mm, cœur 12 mm, aires ≈ 0–30 µm) reste collée à la borne (marge 3 ou 8 mm) : ce n'est pas un simple effet de bord mais une bosse large en début de profil que le modèle ne sait pas représenter autrement ; à interpréter avec prudence.

**Résultat [jauge 2 mm] (C12 s14, `--multi`, échéances de 28 à 113 j parmi les 40 dates retenues).** 11 fissures ; Σw ≈ 195 µm à 37 j, ≈ 250 µm à 52 j, ≈ 299 µm à 113 j (aires : 324 µm) ; RMSE de ≈ 755 µε (41–44 j) à ≈ 1084 µε (113 j). λ : voir « Jauge : ce qu'elle change et ce qui reste robuste ». Durée : ≈ 3 min 30.

**[jauge 5 mm]** Premier essai sur C12 s14 : 3 fissures seulement (X ≈ 51, 61, 67 mm), RMSE ≈ 1400–1600 µε (≈ 900 µε avec les gaussiennes), Σw ≈ 200 → 245 µm. Le noyau exponentiel ne reproduit pas les pics étroits et les plateaux du résidu ; le critère d'ajout s'arrête vite. Résultat à considérer comme exploratoire.

**Paires de fissures rapprochées et λ global [essais à la jauge de 5 mm].** Pour deux fissures voisines (x₁, x₂, d = x₂ − x₁), la superposition linéaire des deux noyaux donne un profil en selle de pics E₁ = β(δ₁ + δ₂e^(−βd)), E₃ = β(δ₁e^(−βd) + δ₂) et de creux E₂ = 2β√(δ₁δ₂)·e^(−βd/2) (δ = COD/2, β = λ). `extraire_paire(E1, E2, E3, d)` inverse ces trois relations : équation scalaire en β (E₂ = 2e^(−βd/2)/(1−e^(−2βd))·√((E₁−E₃e^(−βd))(E₃−E₁e^(−βd)))), puis δ₁ et δ₂ ; vérifié sur des profils synthétiques (β, δ₁, δ₂ retrouvés à 10⁻⁸ près). `estimer_beta` l'applique aux paires de pics consécutifs du résidu lissé (4 mm ≤ d ≤ 60 mm), et le script affiche β médian. L'option `--lambda-global <m⁻¹|auto> [--tol-lambda t]` impose un λ commun à toutes les fissures et dates.

Essais (113 j, λ imposé de 100 à 450 m⁻¹) :
- β par paires : 130 à 380 m⁻¹ selon la paire ; la plupart des paires ont un creux ≤ 0 (fissures séparées, pas d'information sur β). Dispersion d'un facteur ≈ 3 : β n'est pas déterminé précisément.
- Le RMSE diminue de façon monotone quand λ augmente jusqu'à la borne 500 m⁻¹ : les pics sont limités par la jauge de 5 mm, λ n'est pas identifiable par l'ajustement.
- Σw avec λ imposé varie de ≈ 10 % sur s14 (199 à 231 µm) et s15 (344 à 373 µm), de ≈ 20 % sur C34 s14 (256 à 318 µm) ; sur s4 elle passe de 28 à 53 µm (contre 99 µm avec λ libre et 102 µm avec les gaussiennes).
- Le nombre de fissures croît avec λ (s14 : 2 à 5). À même λ, le RMSE reste supérieur à celui des gaussiennes (≈ 900 µε sur s14).

Conclusion provisoire **[jauge 5 mm]** : la méthode donne un ordre de grandeur cohérent de Σw sur s14, s15 et C34 s14, mais λ est mal contraint ; un λ global ≈ 300 m⁻¹ (médiane des paires) est un choix raisonnable. Elle ne remplace pas les gaussiennes pour l'ajustement.
