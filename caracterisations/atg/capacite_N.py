"""Capacité de fixation N (mol CO2 / m3 de pâte saine) à partir des bornes ATG.

Lit data/C12_atg_co2_bornes.csv (sortie de co2_bornes dans le notebook) et écrit
data/C12_atg_N.csv, une ligne par face et par fenêtre :

- N brut : CO2 de l'échantillon en % de m0 × masse volumique de la pâte ;
- N face − cœur : CO2 de la face moins celui du cœur, en % de la masse calcinée
  à 1000 °C (base qui ne varie pas avec la carbonatation), ramené au m3 de pâte
  saine par le rapport m1000/m0 du cœur.

Usage : python capacite_N.py [--rho 1.7]   (masse volumique en g/cm3, provisoire)
"""
import argparse
from pathlib import Path

import pandas as pd

M_CO2 = 44.01  # g/mol
FENETRES = ("450-800", "300-800")

ici = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--rho", type=float, default=1.7, help="masse volumique de la pâte saine (g/cm3)")
args = p.parse_args()
rho = args.rho * 1e6  # g/m3

d = pd.read_csv(ici / "data" / "C12_atg_co2_bornes.csv")
coeur = d[d["Groupe"].str.startswith("Centre")]
faces = d[~d["Groupe"].str.startswith("Centre")]

# m1000/m0 du cœur (moyenne si plusieurs essais)
r_coeur = (coeur["CO2 450-800 [% m0]"] / coeur["CO2 450-800 [% m1000]"]).mean()

lignes = []
for groupe, sub in faces.groupby("Groupe"):
    for w in FENETRES:
        c1000 = f"CO2 {w} [% m1000]"
        delta = sub[c1000].mean() - coeur[c1000].mean()
        lignes.append({
            "Groupe": groupe,
            "Fenetre [°C]": w,
            "n": len(sub),
            "CO2 [% m1000]": round(sub[c1000].mean(), 2),
            "CO2 coeur [% m1000]": round(coeur[c1000].mean(), 2),
            "N brut [mol/m3]": round(rho * sub[f"CO2 {w} [% m0]"].mean() / 100 / M_CO2),
            "N face-coeur [mol/m3]": round(rho * r_coeur * delta / 100 / M_CO2),
        })
for w in FENETRES:
    lignes.append({
        "Groupe": "Centre (C)", "Fenetre [°C]": w, "n": len(coeur),
        "CO2 [% m1000]": round(coeur[f"CO2 {w} [% m1000]"].mean(), 2),
        "N brut [mol/m3]": round(rho * coeur[f"CO2 {w} [% m0]"].mean() / 100 / M_CO2),
    })

out = pd.DataFrame(lignes)
out["N face-coeur [mol/m3]"] = out["N face-coeur [mol/m3]"].astype("Int64")
out.to_csv(ici / "data" / "C12_atg_N.csv", index=False)
print(f"rho = {args.rho} g/cm3, m1000/m0 coeur = {r_coeur:.3f}")
print(out.to_string(index=False))
