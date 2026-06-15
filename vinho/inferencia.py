import pandas as pd

from utils import load, PASTA_MODELOS, COLUNAS_CATEGORICAS

class Inferidor:

    def __init__(self):
        self.colunas_features = load('colunas_features')

    def _prep(self, df_novos):
        dados = pd.get_dummies(
            df_novos, columns=[c for c in COLUNAS_CATEGORICAS if c in df_novos.columns],
            drop_first=True, dtype=int
        )
        return dados.reindex(columns=self.colunas_features, fill_value=0)

    def predict(self, df_novos, nome_modelo):
        modelo = load(nome_modelo)
        dados  = self._prep(df_novos)
        return modelo.predict(dados), modelo.predict_proba(dados), modelo.classes_

    def report(self, df_novos, nome_modelo, rotulo='modelo'):
        classes, probs, notas = self.predict(df_novos, nome_modelo)
        print(f'\n--- {rotulo} ---')
        for i, classe in enumerate(classes):
            print(f'  Vinho {i + 1}: qualidade prevista = {classe}')
            distrib = ' | '.join(
                f'nota {nota}: {p:.1%}'
                for nota, p in zip(notas, probs[i]) if p >= 0.01
            )
            print(f'    distribuicao -> {distrib}')


if __name__ == "__main__":

    vinhos_novos = pd.DataFrame([
        {   #vinho tinto encorpado, acidez alta, pouco alcool
            'fixed acidity': 9.2, 'volatile acidity': 0.52, 'citric acid': 0.31,
            'residual sugar': 2.4, 'chlorides': 0.083, 'free sulfur dioxide': 8,
            'total sulfur dioxide': 28, 'density': 0.9985, 'pH': 3.28,
            'sulphates': 0.68, 'alcohol': 10.1, 'wine_type': 'red',
        },
        {   # vinho branco leve, residual sugar alto, bom alcool
            'fixed acidity': 6.1, 'volatile acidity': 0.18, 'citric acid': 0.42,
            'residual sugar': 8.7, 'chlorides': 0.022, 'free sulfur dioxide': 48,
            'total sulfur dioxide': 142, 'density': 0.9935, 'pH': 3.14,
            'sulphates': 0.47, 'alcohol': 11.9, 'wine_type': 'white',
        },
    ])

    inferidor = Inferidor()

    print('=== Predicao de qualidade para vinhos novos ===')
    print('(quality: nota de 0 a 10 atribuida por especialistas)')

    inferidor.report(vinhos_novos, 'classificador_rf', rotulo='Random Forest')
    inferidor.report(vinhos_novos, 'classificador_gb', rotulo='Gradient Boosting')
    inferidor.report(vinhos_novos, 'classificador_et', rotulo='Extra Trees')
