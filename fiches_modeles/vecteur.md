# Fiche modèle : Prédiction du vecteur d'attaque : NETWORK ou LOCAL

- **Date** : 2026-12-13 · **scikit-learn** : 1.8.0
- **Tâche** : classification binaire (NETWORK / LOCAL)
- **Données** : 600 CVE avec score CVSS v3 (75.0% de NETWORK) · CISA KEV enrichi par le NVD (8 juin 2022)
- **Entrée** : description textuelle uniquement (TF-IDF, mots et paires de mots)
- **Modèle retenu** : Naive Bayes (Complement) · règle de sélection : meilleure exactitude équilibrée en validation croisée par groupes
- **Seuil de décision** : 0.50 (standard)

## Performances (jeu de test, utilisé une fois ; IC 95 % bootstrap par groupes)
|  | valeur [IC 95 %] |
|---|---|
| Rappel | 0.878 [0.761 ; 0.952] |
| Précision | 0.919 [0.815 ; 0.982] |
| Exactitude équilibrée | 0.822 [0.690 ; 0.916] |
| ROC-AUC | 0.901 [0.799 ; 0.969] |
| PR-AUC | 0.956 [0.885 ; 0.992] |

## Validation temporelle (apprentissage avant 2021, test à partir de 2021)
|  | valeur [IC 95 %] |
|---|---|
| Rappel | 0.884 [0.820 ; 0.943] |
| Précision | 0.865 [0.798 ; 0.926] |
| Exactitude équilibrée | 0.781 [0.695 ; 0.859] |
| ROC-AUC | 0.875 [0.807 ; 0.934] |
| PR-AUC | 0.929 [0.876 ; 0.972] |

## Limites
- Petit jeu de données : intervalles de confiance larges, résultats sensibles au découpage.
- Toutes les CVE du catalogue sont exploitées : le modèle ne prédit pas l'exploitation.
- Le modèle estime une caractéristique à partir du texte ; il **assiste** l'analyste et ne le remplace pas.
- Texte en anglais uniquement.
