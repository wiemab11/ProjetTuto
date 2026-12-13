# Fiche modèle : Prédiction de la gravité : CRITICAL ou non

- **Date** : 2026-12-13 · **scikit-learn** : 1.8.0
- **Tâche** : classification binaire (CRITICAL / non critique)
- **Données** : 609 CVE avec score CVSS v3 (34.6% de CRITICAL) · CISA KEV enrichi par le NVD (8 juin 2022)
- **Entrée** : description textuelle uniquement (TF-IDF, mots et paires de mots)
- **Modèle retenu** : Régression logistique · règle de sélection : meilleure PR-AUC en validation croisée par groupes
- **Seuil de décision** : 0.36 (rappel ≥ 90 % en validation croisée)

## Performances (jeu de test, utilisé une fois ; IC 95 % bootstrap par groupes)
|  | valeur [IC 95 %] |
|---|---|
| Rappel | 0.884 [0.778 ; 0.972] |
| Précision | 0.514 [0.377 ; 0.645] |
| Exactitude équilibrée | 0.717 [0.588 ; 0.827] |
| ROC-AUC | 0.835 [0.719 ; 0.915] |
| PR-AUC | 0.720 [0.557 ; 0.853] |

## Validation temporelle (apprentissage avant 2021, test à partir de 2021)
|  | valeur [IC 95 %] |
|---|---|
| Rappel | 0.889 [0.800 ; 0.969] |
| Précision | 0.615 [0.513 ; 0.714] |
| Exactitude équilibrée | 0.784 [0.725 ; 0.840] |
| ROC-AUC | 0.891 [0.844 ; 0.937] |
| PR-AUC | 0.844 [0.767 ; 0.909] |

## Limites
- Petit jeu de données : intervalles de confiance larges, résultats sensibles au découpage.
- Toutes les CVE du catalogue sont exploitées : le modèle ne prédit pas l'exploitation.
- Le modèle estime une caractéristique à partir du texte ; il **assiste** l'analyste et ne le remplace pas.
- Texte en anglais uniquement.
