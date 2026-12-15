"""
triage_api.py : interface de prédiction KEV-Triage pour la plateforme, l'API (FastAPI) et le chatbot.

Une seule fonction publique : predire(description) -> dict
  - gravité         : probabilité d'être CRITICAL et décision au seuil retenu
  - vecteur d'attaque : NETWORK ou LOCAL (avec probabilité)
  - famille de CWE  : famille prédite et probabilités par famille

Les modèles sont chargés depuis le dossier models/ (créé par les notebooks CISA_ML_1/2/3).
Les prédictions sont des ESTIMATIONS à partir du texte : elles assistent l'analyste, elles ne remplacent
ni le score CVSS officiel ni la classification du MITRE.
"""
from pathlib import Path

import joblib

_MODELS_DIR = Path(__file__).with_name('models')
_BUNDLES = {}
for _task in ('gravite', 'vecteur', 'familles'):
    _file = _MODELS_DIR / f'{_task}.joblib'
    if _file.exists():
        _BUNDLES[_task] = joblib.load(_file)


def modeles_disponibles():
    """Liste des tâches pour lesquelles un modèle est chargé."""
    return sorted(_BUNDLES)
def verifier_modeles():
    """Vérifie la disponibilité des trois modèles nécessaires."""

    modeles_requis = {"gravite", "vecteur", "familles"}
    modeles_absents = modeles_requis - set(_BUNDLES)

    if modeles_absents:
        raise RuntimeError(
            f"Modèles manquants : {', '.join(sorted(modeles_absents))}"
        )

    return True


def predire(description: str) -> dict:
    """Prédit gravité, vecteur d'attaque et famille de CWE à partir de la description d'une vulnérabilité."""
    if not description or not description.strip():
        raise ValueError('La description est vide.')
    if not _BUNDLES:
        raise RuntimeError("Aucun modèle trouvé dans models/ : exécute d'abord les notebooks CISA_ML_1 à 3.")

    out = {}
    if 'gravite' in _BUNDLES:
        b = _BUNDLES['gravite']
        p = float(b['model'].predict_proba([description])[0, 1])
        out['gravite'] = {'proba_critical': round(p, 3), 'critical': p >= b['threshold'],
                          'seuil': round(b['threshold'], 2)}
    if 'vecteur' in _BUNDLES:
        b = _BUNDLES['vecteur']
        p = float(b['model'].predict_proba([description])[0, 1])
        out['vecteur'] = {'vecteur': 'NETWORK' if p >= b['threshold'] else 'LOCAL', 'proba_network': round(p, 3)}
    if 'familles' in _BUNDLES:
        b = _BUNDLES['familles']
        proba = b['model'].predict_proba([description])[0]
        probs = {c: round(float(v), 3) for c, v in zip(b['classes'], proba)}
        out['famille_cwe'] = {'famille': max(probs, key=probs.get), 'probabilites': probs}
    return out
