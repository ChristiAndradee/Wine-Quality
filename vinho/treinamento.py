import os
from pprint import pprint
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              ExtraTreesClassifier)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

from utils import save, PASTA_PLOTS

METRICA_BUSCA = 'f1_macro'

class Treinador:

    def __init__(self, cv=3, semente=42, verbose=1, n_jobs=-1):
        self.cv      = cv
        self.semente = semente
        self.verbose = verbose
        self.n_jobs  = n_jobs

    def _search(self, estimador, grade, X, y, n_iter, nome='modelo'):
        busca = RandomizedSearchCV(
            estimator=estimador, param_distributions=grade, n_iter=n_iter,
            cv=self.cv, scoring=METRICA_BUSCA, verbose=self.verbose,
            n_jobs=self.n_jobs, random_state=self.semente,
        )
        busca.fit(X, y)
        return busca.best_estimator_, busca.best_params_
    
    def fit_rf(self, X_train, y_train, n_iter=8):
        grade = {
            'n_estimators': [200, 300, 400], 'max_features': ['sqrt', 'log2'],
            'max_depth': [None, 20, 30, 40], 'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],   'criterion': ['gini', 'entropy'],
        }
        melhor, _ = self._search(
            RandomForestClassifier(random_state=self.semente, n_jobs=self.n_jobs),
            grade, X_train, y_train, n_iter, 'Random Forest')
        save(melhor, 'classificador_rf')
        return melhor

    def fit_et(self, X_train, y_train, n_iter=8):
        grade = {
            'n_estimators': [200, 300, 400], 'max_features': ['sqrt', 'log2'],
            'max_depth': [None, 20, 30, 40], 'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],   'criterion': ['gini', 'entropy'],
            'bootstrap': [False, True],
        }
        melhor, _ = self._search(
            ExtraTreesClassifier(random_state=self.semente, n_jobs=self.n_jobs),
            grade, X_train, y_train, n_iter, 'Extra Trees')
        save(melhor, 'classificador_et')
        return melhor

    def fit_gb(self, X_train, y_train, n_iter=5):
        grade = {
            'n_estimators': [100, 150, 200, 300], 'learning_rate': [0.05, 0.1, 0.2],
            'max_depth': [2, 3, 4],               'min_samples_leaf': [1, 5, 10],
            'subsample': [0.8, 1.0],              'max_features': ['sqrt', None],
        }
        melhor, _ = self._search(
            GradientBoostingClassifier(random_state=self.semente),
            grade, X_train, y_train, n_iter, 'Gradient Boosting')
        save(melhor, 'classificador_gb')
        return melhor

    def evaluate(self, modelo, X_test, y_test, nome_modelo='modelo'):
        y_pred = modelo.predict(X_test)

        acuracia     = accuracy_score(y_test, y_pred)
        f1_macro     = f1_score(y_test, y_pred, average='macro')
        f1_ponderado = f1_score(y_test, y_pred, average='weighted')

        rotulos = sorted(y_test.unique())
        mc = confusion_matrix(y_test, y_pred, labels=rotulos)
        acc_por_classe = mc.diagonal() / mc.sum(axis=1)

        print(f'\n[ Resultados :: {nome_modelo} ]')
        print(f'  Acuracia global ...... {acuracia:.4f}')
        print(f'  F1-score (macro) ..... {f1_macro:.4f}')
        print(f'  F1-score (ponderado).. {f1_ponderado:.4f}')
        print(f'  Acuracia por classe (recall):')
        for rotulo, acc in zip(rotulos, acc_por_classe):
            print(f'    qualidade {rotulo}: {acc:.4f}  '
                  f'({mc[rotulos.index(rotulo)].sum()} amostras no teste)')
        print('\n  Relatorio de classificacao:')
        print(classification_report(y_test, y_pred, zero_division=0))

        os.makedirs(PASTA_PLOTS, exist_ok=True)
        ConfusionMatrixDisplay.from_estimator(modelo, X_test, y_test)
        plt.title(f'Matriz de Confusao :: {nome_modelo}')
        plt.tight_layout()
        plt.savefig(os.path.join(PASTA_PLOTS, f'Vinho_{nome_modelo}_confusion_matrix.png'))
        plt.close()

        return {'modelo': nome_modelo, 'acuracia': acuracia,
                'f1_macro': f1_macro, 'f1_ponderado': f1_ponderado}

    def importance(self, modelo, nomes_colunas, nome_modelo='modelo'):
        imp = pd.Series(modelo.feature_importances_, index=nomes_colunas).sort_values(ascending=False)

        print(f'\n[ Importância dos atributos :: {nome_modelo} ]')
        for attr, peso in imp.items():
            print(f'  {attr:<22} {peso:.4f}')

        os.makedirs(PASTA_PLOTS, exist_ok=True)
        plt.figure(figsize=(8, 5))
        imp.sort_values().plot(kind='barh', color='#7b1e3a')
        plt.title(f'Importância dos atributos :: {nome_modelo}')
        plt.xlabel('Importância')
        plt.tight_layout()
        plt.savefig(os.path.join(PASTA_PLOTS, f'Vinho_{nome_modelo}_importancias.png'))
        plt.close()
        return imp
