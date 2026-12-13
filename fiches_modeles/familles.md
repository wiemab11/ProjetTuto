# Fiche modèle : familles de faiblesse (CWE)

- **Date** : 2026-12-13 · **scikit-learn** : 1.8.0
- **Tâche** : classification multi-classes, 6 familles (Accès / Auth., Autres, Entrées / Fichiers, Info. / Crypto, Injection, Mémoire)
- **Données** : 512 CVE avec score CVSS v3 et un CWE informatif · CISA KEV enrichi par le NVD (8 juin 2022)
- **Règle de regroupement** : dictionnaire `CWE_FAMILIES` (ml_utils.py), 60 CWE informatifs présents parmi les CVE scorées (64 dans toute la base) → 6 familles
- **Entrée** : description textuelle uniquement (TF-IDF, mots et paires de mots)
- **Modèle retenu** : SVM linéaire · règle de sélection : meilleur F1 macro en validation croisée par groupes

## Performances (jeu de test, utilisé une fois ; IC 95 % bootstrap par groupes)
|  | valeur [IC 95 %] |
|---|---|
| F1 macro | 0.679 [0.510 ; 0.808] |
| Exactitude équilibrée | 0.661 [0.527 ; 0.817] |

## Validation temporelle (apprentissage avant 2021, test à partir de 2021)
|  | valeur [IC 95 %] |
|---|---|
| F1 macro | 0.515 [0.438 ; 0.599] |
| Exactitude équilibrée | 0.544 [0.471 ; 0.654] |

## Limites
- Familles rares (Info. / Crypto, Autres : ~20 CVE) : résultats fragiles.
- Le regroupement en familles est un choix de modélisation, discutable.
- Le modèle assiste l'analyste ; il ne remplace pas la classification officielle du MITRE.
- Texte en anglais uniquement.
