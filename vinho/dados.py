import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

from utils import save, PASTA_DATASETS, COLUNAS_CATEGORICAS

# Nomes das colunas conforme o arquivo winequality.names (Cortez et al., 2009).
# 11 atributos físico-químicos de entrada + atributo de saída 'quality'.
COLUNAS = [
    'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
    'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
    'pH', 'sulphates', 'alcohol', 'quality',
]


class PreparadorDados:
    """Concentra todo o fluxo de dados: monta a base única (tintos + brancos),
    trata, codifica, divide em treino/teste e balanceia o treino com SMOTE."""

    COLUNA_ALVO = 'quality'

    def __init__(self, proporcao_teste=0.3, semente=42, remover_duplicatas=True,
                 smote_antes_split=True):
        self.proporcao_teste = proporcao_teste
        self.semente = semente
        self.remover_duplicatas = remover_duplicatas
        self.smote_antes_split = smote_antes_split
        self.caminho_tinto     = f'{PASTA_DATASETS}/winequality-red.csv'
        self.caminho_branco    = f'{PASTA_DATASETS}/winequality-white.csv'
        self.caminho_combinado = f'{PASTA_DATASETS}/winequality-combined.csv'

    def build(self):
        """Lê os dados dos vinhos tintos e brancos, aplica os nomes das colunas,
        marca a origem (wine_type) e grava a base combinada em datasets/."""
        tinto  = pd.read_csv(self.caminho_tinto,  sep=';')
        branco = pd.read_csv(self.caminho_branco, sep=';')

        tinto.columns  = COLUNAS
        branco.columns = COLUNAS

        tinto['wine_type']  = 'red'
        branco['wine_type'] = 'white'

        base = pd.concat([tinto, branco], ignore_index=True)
        base.to_csv(self.caminho_combinado, sep=';', index=False)

        print(f'Base única montada -> {base.shape[0]} amostras, {base.shape[1]} colunas')
        print(f'  (tintos: {tinto.shape[0]} | brancos: {branco.shape[0]})')
        print(f'  arquivo gravado em: {self.caminho_combinado}\n')
        return base

    def clean(self, base):
        """Remove duplicatas exatas e codifica a coluna categórica wine_type."""
        base_tratada = base.copy()

        if self.remover_duplicatas:
            antes = base_tratada.shape[0]
            base_tratada = base_tratada.drop_duplicates().reset_index(drop=True)
            print(f'Duplicatas exatas removidas: {antes - base_tratada.shape[0]} '
                  f'(restaram {base_tratada.shape[0]} amostras)')

        print(f'Valores ausentes na base: {int(base_tratada.isnull().sum().sum())}\n')

        base_tratada = pd.get_dummies(
            base_tratada, columns=COLUNAS_CATEGORICAS, drop_first=True, dtype=int
        )
        return base_tratada

    def _smote(self, X, y):
        menor_classe = min(Counter(y).values())
        k_vizinhos   = min(5, menor_classe - 1)
        bal = SMOTE(random_state=self.semente, k_neighbors=k_vizinhos)
        X_bal, y_bal = bal.fit_resample(X, y)
        return X_bal, y_bal, k_vizinhos, menor_classe

    def split(self, base_codificada):
        X = base_codificada.drop(columns=[self.COLUNA_ALVO])
        y = base_codificada[self.COLUNA_ALVO]

        save(list(X.columns), 'colunas_features')

        if self.smote_antes_split:
            print(f'Distribuição das classes pré-SMOTE (base inteira) -> '
                  f'{dict(sorted(Counter(y).items()))}')
            X, y, k, menor = self._smote(X, y)
            print(f'(SMOTE com k_neighbors={k}, ajustado à menor classe = {menor})')
            print(f'Distribuição das classes pós-SMOTE  -> {dict(sorted(Counter(y).items()))}')
            print('  >> SMOTE aplicado ANTES do split (sobre a base inteira)\n')
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.proporcao_teste, random_state=self.semente, stratify=y)
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.proporcao_teste, random_state=self.semente, stratify=y)
            print(f'Distribuição das classes pré-SMOTE  -> {dict(sorted(Counter(y_train).items()))}')
            X_train, y_train, k, menor = self._smote(X_train, y_train)
            print(f'(SMOTE com k_neighbors={k}, ajustado à menor classe = {menor})')
            print(f'Distribuição das classes pós-SMOTE  -> {dict(sorted(Counter(y_train).items()))}')
            print('  >> SMOTE aplicado SÓ no treino, depois do split\n')

        return X_train, X_test, y_train, y_test

    def run(self):
        base             = self.build()
        base_codificada  = self.clean(base)
        X_train, X_test, y_train, y_test = self.split(base_codificada)

        print('Conjuntos prontos após o balanceamento:')
        print(f'  treino  X={X_train.shape}  y={y_train.shape}')
        print(f'  teste   X={X_test.shape}  y={y_test.shape}\n')

        return X_train, X_test, y_train, y_test
