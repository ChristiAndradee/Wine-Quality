from utils import save
from dados import PreparadorDados
from treinamento import Treinador

if __name__ == "__main__":
    print('==================================================')
    print('  Classificador de Qualidade de Vinhos (Vinho Verde)')
    print('  Tres metaestimadores de ensemble: RF, GB e ExtraTrees')
    print('==================================================\n')

    preparador = PreparadorDados()
    X_train, X_test, y_train, y_test = preparador.run()

    treinador = Treinador()

    print('>> Treino em andamento :: Random Forest')
    rf = treinador.fit_rf(X_train, y_train)

    print('\n>> Treino em andamento :: Gradient Boosting')
    gb = treinador.fit_gb(X_train, y_train)

    print('\n>> Treino em andamento :: Extra Trees')
    et = treinador.fit_et(X_train, y_train)

    modelos = {'Random Forest': rf, 'Gradient Boosting': gb, 'Extra Trees': et}

    print('\n>> Comparando o desempenho dos modelos')
    resultados = [treinador.evaluate(m, X_test, y_test, nome)
                  for nome, m in modelos.items()]

    melhor = max(resultados, key=lambda r: r['f1_macro'])
    save(melhor['modelo'], 'melhor_modelo')

    treinador.importance(modelos[melhor['modelo']], list(X_train.columns), melhor['modelo'])

    print('\n==================================================')
    print('  Quadro comparativo final')
    print('==================================================')
    print(f"  {'Modelo':<22}{'Acur.':>8}{'F1-macro':>10}{'F1-pond.':>10}")
    for r in resultados:
        print(f"  {r['modelo']:<22}{r['acuracia']:>8.4f}{r['f1_macro']:>10.4f}{r['f1_ponderado']:>10.4f}")
    print('--------------------------------------------------')
    print(f"  Melhor modelo: {melhor['modelo']}  (F1-macro = {melhor['f1_macro']:.4f})")
    print('==================================================')
