'''Interface de prédiction KEV-Triage, à importer dans l'application.'''
from pathlib import Path
import joblib
import pandas as pd

_B = joblib.load(Path(__file__).with_name('kev_triage_model.joblib'))


def predire(description: str, editeur: str = None, cwe: str = None) -> dict:
    '''Estime si une vulnérabilité est CRITICAL à partir de sa description.

    description : texte de la vulnérabilité (anglais de préférence)
    editeur     : nom de l'éditeur (facultatif)
    cwe         : identifiant CWE, par ex. 'CWE-78' (facultatif)
    '''
    vendor = (editeur or '').strip().lower()
    if vendor not in _B['known_vendors']:
        vendor = 'autres'
    cwe_f = cwe if cwe in _B['known_cwe'] else 'inconnu'

    row = pd.DataFrame([{'text': description, 'vendor_top': vendor, 'cwe_feat': cwe_f}])
    p = float(_B['model'].predict_proba(row)[0, 1])

    if p >= _B['high_threshold']:
        niveau = 'URGENT'
    elif p >= _B['threshold']:
        niveau = 'A SURVEILLER'
    else:
        niveau = 'STANDARD'
    return {'proba_critical': round(p, 3), 'critical': p >= _B['threshold'], 'priorite': niveau}
