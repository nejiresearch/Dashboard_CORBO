# Caractérisations complémentaires

Données et scripts des analyses qui complètent les mesures par fibres optiques. Un dossier par technique, autonome : son README, ses scripts, ses données (`data/`) et ses figures (`figures/`). Le dashboard ne lit pas ces dossiers.

| Technique | Échantillons | Date | Contenu | Figure |
|---|---|---|---|---|
| [MEB-EDS](eds/README.md) | C12 : cœur, fond de moule, face de remplissage (1 et 4 mm) | 21 déc. 2026 | Rapport d'intensités Ca Kα / Si Kα, matrice et agglomérats de silice | [Fig_EDS_C12](eds/figures/Fig_EDS_C12.png) |
| [Coupe](coupe/README.md) | C12 : section contenant l'axe Z, 153 jours | 15 déc. 2026 | Profondeur du front par face, sur photo | [Fig_coupe_C12](coupe/figures/Fig_coupe_C12.png) |
| [Micro-tomographie X](uct/README.md) | Cylindre compagnon 1, de 0 à 4 mois | 2026 | Profils de niveau de gris, front en √t, comparaison avec C12 | [Fig_uCT_fronts](uct/figures/Fig_uCT_fronts.png) |
| [ATG](atg/README.md) | C12 : face de remplissage, fond de moule, cœur | 18 déc. 2026 | TG/DTG, CO₂ fixé encadré entre les fenêtres 450–800 et 300–800 °C | [Fig_ATG_C12](atg/figures/Fig_ATG_C12.png) |

Nommage des données : `<cube>_<technique>_<contenu>`. Les fichiers bruts volumineux (`.bcf`, `.zarr.zip`…) restent hors du dépôt.
