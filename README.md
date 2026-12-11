# 🏆 Data Tour 2026 — Détection de Fraude Mobile Money

> **Compétition de Machine Learning** — phase nationale Côte d'Ivoire · Métrique : PR-AUC (Average Precision)
> **Équipe :** OUTLIERS (3 membres)
> **Classement privé final :** 1ʳᵉ place du leaderboard — public 0.35544 · **privé 0.35701**

---

## 📌 Contexte

Les services de **Mobile Money** sont au cœur de l'inclusion financière en Afrique de l'Ouest.
Le challenge : attribuer à chacune des **430 100 transactions de test** une probabilité de fraude, à partir de **1,29 million de transactions d'entraînement**.

Deux pièges rendent le problème difficile :

- **Déséquilibre de classes** : ~11 % de fraude → l'accuracy est trompeuse, la PR-AUC mesure ce qui compte (classer les fraudes en tête).
- **Le test est dans le futur** : entraînement sur les périodes 0–105, test sur 106–143. Une validation croisée aléatoire surestime la performance.

---

## 📁 Structure du dépôt

```
DATA_TOUR/
│
├── solution_finale/                         ← ✅ SOLUTION FINALE (à utiliser)
│   ├── solution.ipynb                       ← Pipeline final, déterministe + empreinte MD5
│   ├── solution_reproductible_monothread.ipynb ← Variante mono-thread (garantie max. inter-machines)
│   ├── requirements.txt                     ← Versions exactes des bibliothèques
│   └── setup_environnement.txt              ← Guide d'installation de l'environnement
│
├── docs/                                    ← Documentation & présentation
│   ├── ETUDE_DE_CAS.md                      ← Étude de cas complète (portfolio)
│   ├── Presentation_OUTLIERS.pptx           ← Support de présentation (8 slides)
│   ├── Dossier_Defense_Technique_OUTLIERS.docx ← Explication détaillée du notebook et des 3 modèles
│   ├── Guide_Presentation_OUTLIERS.docx     ← Script oral + questions/réponses
│   └── Rapport_V9.docx                      ← Rapport technique (pipeline, analyses, phase 2)
│
├── fraud_detection.ipynb                    ← Historique : pipeline V1 (baseline)
├── fraud_detection_v2.ipynb                 ← Historique : V2
├── fraud_detection_optimized.ipynb          ← Historique : V1.5
├── submission.csv / sample_submission.csv
└── *.png                                    ← Visualisations EDA / évaluation
```

> ⚠️ `train.csv` (155 MB) et `test.csv` (52 MB) ne sont pas versionnés (trop lourds) — à télécharger depuis la plateforme.

---

## 🔄 Pipeline de la solution finale

```
Données brutes (train + test fusionnés pour les agrégats, label du test masqué)
     │
     ▼
1. Feature engineering      → ~50 variables, 7 familles (anomalies de solde, ratios,
     │                         profils émetteur/destinataire, vélocité, stats par opération,
     │                         schémas de fraude : compte vidé, mule, collecteur…)
     ▼
2. Target encoding OOF      → taux de fraude historique des comptes et des paires,
     │                         calculé out-of-fold (anti-fuite) avec lissage bayésien
     ▼
3. Modélisation             → LightGBM + XGBoost + CatBoost
     │                         3 seeds × 5 folds × 3 modèles = 45 entraînements
     ▼
4. Ensemble                 → seed averaging + recherche des poids sur OOF
     │                         (LightGBM dominant : ~0.85 / 0.05 / 0.10)
     ▼
5. Calibration & contrôles  → Platt scaling, 3 assertions bloquantes, empreinte MD5
```

---

## 🔍 Découvertes clés

| Découverte | Impact |
|---|---|
| **100 % de la fraude est dans une seule opération (`op_03`)**, structure stable dans le temps | Filet de sécurité : les 64 % de transactions hors `op_03` sont sans risque |
| **Le signal principal est l'identité du compte** (≈100 % des comptes du test déjà vus en train) | Le target encoding OOF porte l'essentiel de la performance — « la feature décide, pas l'algorithme » |
| **Graphe émetteur → destinataire strictement bipartite** | Les features de graphe avancées sont structurellement vides |
| **Bruit du leaderboard public ≈ ±0.008** (bootstrap) | Les écarts entre versions étaient indistinguables sur le public → décisions prises sur une validation temporelle |

---

## 🧭 Méthodologie de validation

- **Boussole d'extrapolation temporelle** : entraîner sur le passé, valider sur un futur éloigné, sur plusieurs fenêtres. Un changement n'est retenu que s'il améliore la moyenne **et** le pire cas, au-delà du bruit.
- **Pistes testées et écartées** (documentées dans `docs/`) : réseau de neurones (MLP), ExtraTrees, HistGradientBoosting, stacking, calibration par segment, pseudo-labeling, features de séquence/graphe 2ᵉ ordre.

---

## 📈 Résultats

| Étape | Score |
|---|---|
| V1 (baseline LGB+XGB+CAT) | 0.34986 (public) |
| Solution finale — leaderboard public (30 %) | 0.35544 |
| Solution finale — leaderboard privé (100 %) | **0.35701 — 1ʳᵉ place** |

Le score **privé est supérieur au public** : le modèle généralise, il n'est pas sur-ajusté au classement visible.

---

## ⚠️ Leçon de reproductibilité

Lors de la vérification officielle, la ré-exécution du notebook a produit **0.355980** au lieu du score enregistré **0.357008** — un écart supérieur à la tolérance du règlement. La cause identifiée côté code : l'entraînement multi-thread (`n_jobs=-1`) rend les additions flottantes non déterministes, ce qui change le point d'arrêt de l'early stopping d'une exécution à l'autre.

**Correctifs appliqués dans `solution_finale/` :**

- graine fixée sur chaque modèle (`seed` / `random_seed`) et sur les découpages KFold ;
- LightGBM en `deterministic=True` avec nombre de threads fixé ;
- cellule finale qui affiche l'**empreinte MD5** du fichier de soumission.

✅ Vérifié : deux exécutions complètes de `solution.ipynb` donnent **le même MD5**.
Pour une garantie maximale sur une machine différente, utiliser `solution_reproductible_monothread.ipynb` (tout en mono-thread, plus lent).

---

## 🚀 Reproduire la solution

```bash
pip install -r solution_finale/requirements.txt
# placer train.csv, test.csv, sample_submission.csv à côté du notebook
jupyter nbconvert --to notebook --execute solution_finale/solution.ipynb \
    --ExecutePreprocessor.timeout=-1
```

Sortie : `submission_v13.csv` + empreinte MD5 affichée en fin de notebook. Exécuter deux fois et comparer les MD5.

---

## 👥 Équipe OUTLIERS

| Nom | Rôle |
|-----|------|
| AKE IVAN JUNIOR | Data Scientist — Modélisation & Feature Engineering |
| SORO FALIBETA (@donsfak) | Data Scientist |
| DJIBO HAMIDOU | Data Scientist |

*Data Tour 2026 — phase nationale Côte d'Ivoire*
