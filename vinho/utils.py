import os
from pickle import dump, load as pkl_load

_RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASTA_DATASETS = os.path.join(_RAIZ, 'datasets')
PASTA_MODELOS  = os.path.join(_RAIZ, 'models')
PASTA_PLOTS    = os.path.join(_RAIZ, 'plots')

COLUNAS_CATEGORICAS = ['wine_type']

def save(objeto, nome_arquivo):
    """Persiste qualquer objeto em models/Vinho_<nome_arquivo>.pkl."""
    os.makedirs(PASTA_MODELOS, exist_ok=True)
    caminho = os.path.join(PASTA_MODELOS, f'Vinho_{nome_arquivo}.pkl')
    dump(objeto, open(caminho, 'wb'))


def load(nome_arquivo):
    """Carrega models/Vinho_<nome_arquivo>.pkl."""
    caminho = os.path.join(PASTA_MODELOS, f'Vinho_{nome_arquivo}.pkl')
    return pkl_load(open(caminho, 'rb'))
