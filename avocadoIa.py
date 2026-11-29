import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import kagglehub
from kagglehub import KaggleDatasetAdapter

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error

df = kagglehub.dataset_load(
    KaggleDatasetAdapter.PANDAS,
    "neuromusic/avocado-prices",
    "avocado.csv"
)

#Convertendo data para o Pandas
df["Date"] = pd.to_datetime(df["Date"])

# Extraindo informações temporais
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month

#Removendo variáveis que não serão utilizadas
df = df.drop(columns=[
    "Unnamed: 0",
    "Small Bags",
    "XLarge Bags",
    "Large Bags",
    "year"
])

#Aplicando o One Hot Encoding
df = pd.get_dummies(
    df,
    columns=["type", "region"],
    dtype=int
)

# Ordenando os registros cronologicamente
df = df.sort_values("Date")

# Evitando vazamento temporal
limitDate = pd.Timestamp("2018-01-01")

# Separando treinamento e teste pela data
train = df["Date"] < limitDate
test = df["Date"] >= limitDate

# Separando as train e a variável alvo
xTrain = df.loc[train].drop(
    columns=["AveragePrice", "Date"]
)

yTrain = df.loc[train, "AveragePrice"]

xTest = df.loc[test].drop(
    columns=["AveragePrice", "Date"]
)

yTest = df.loc[test, "AveragePrice"]

# Separando as variaveis do Forward Selection
selectionSampleSize = min(1000, len(xTrain))

selectionIndices = np.linspace(
    0,
    len(xTrain) -1,
    selectionSampleSize,
    dtype=int
)

xForwardSelection = xTrain.iloc[selectionIndices]
yForwardSelection = yTrain.iloc[selectionIndices]

# Modelo 1 - Utilização de todas as variáveis
modelPipelineAllVariables = make_pipeline(
    SimpleImputer(strategy = "median"),
    MinMaxScaler(),
    SVR(C = 1.0, epsilon = 0.2, kernel = "rbf")
)

# Modelo 2 - Seleção de atributos com Forward Selection
modelPipelineSelection = make_pipeline(
    SimpleImputer(strategy = "median"),
    MinMaxScaler(),
    SVR(C = 1.0, epsilon = 0.2, kernel = "rbf"))

timeSeriesCV = TimeSeriesSplit(n_splits=3)

forwardSelection = SequentialFeatureSelector(
    estimator = modelPipelineSelection,
    n_features_to_select = 10,
    direction = "forward",
    scoring = "neg_mean_absolute_error",
    cv = timeSeriesCV,
    n_jobs = -1)

forwardSelection.fit(xForwardSelection, yForwardSelection)
forwardSelectedFeatures = xTrain.columns[forwardSelection.get_support()]

print("\nVariáveis selecionadas pelo Forward Selection:")
print(forwardSelectedFeatures.tolist())

# Criando datasets somente com as variáveis selecionadas
xTrainForwardSelected = xTrain[forwardSelectedFeatures]
xTestForwardSelected = xTest[forwardSelectedFeatures]

# Pipeline final do Forward Selection
modelPipelineForwardSelection = make_pipeline(
    SimpleImputer(strategy = "median"),
    MinMaxScaler(),
    SVR(C = 1.0, epsilon = 0.2, kernel = "rbf")
)

# Modelo 3 - Redução de dimensionalidade com PCA
modelPipelinePCA = make_pipeline(
    SimpleImputer(strategy = "median"),
    MinMaxScaler(),
    PCA(n_components = 0.45),
    SVR(C = 1.0, epsilon = 0.2, kernel = "rbf")
)

# Treino e predição Modelo 1
modelPipelineAllVariables.fit(xTrain, yTrain)
predictionAllVariables = modelPipelineAllVariables.predict(xTest)

# Treino e predição do Modelo 2
modelPipelineForwardSelection.fit(xTrainForwardSelected, yTrain)
predictionForwardSelection = modelPipelineForwardSelection.predict(xTestForwardSelected)

# Treino e predição do Modelo 3
modelPipelinePCA.fit(xTrain, yTrain)
predictionPCA = modelPipelinePCA.predict(xTest)

# Quantidade de componentes utilizadas
pcaModel = modelPipelinePCA.named_steps["pca"]

print("\nQuantidade de componentes utilizadas pelo PCA:", pcaModel.n_components_)
print("variância explicada acumulada:", pcaModel.explained_variance_ratio_.sum())

def evaluateModel(yTest, prediction):

    results = []

    # Avaliação de cada modelo
    for modelName, yPredicted in prediction.items():

        mae = mean_absolute_error(yTest, yPredicted)
        mse = mean_squared_error(yTest, yPredicted)
        rmse = np.sqrt(mse)

        results.append({
            "Modelo": modelName,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse
        })

    # Criação da tabela comparativa
    resultTable = pd.DataFrame(results)

    # Ordenação pelo menor MAE
    rankingTable = resultTable.sort_values(
        by="MAE",
        ascending=True
    ).reset_index(drop=True)

    rankingTable.index += 1
    rankingTable.index.name = "Ranking"

    # Exibição dos resultados
    print("\n===== COMPARAÇÃO DOS MODELOS =====")
    print(resultTable.round(4).to_string(index=False))

    print("\n===== RANKING DOS MODELOS (MENOR MAE) =====")
    print(rankingTable.round(4))

    # Gráfico comparativo
    plotTable = resultTable.set_index("Modelo")

    plotTable.plot(
        kind="bar",
        figsize=(10, 6),
        width=0.75
    )

    plt.title("Comparação das métricas dos modelos SVR")
    plt.xlabel("Modelos")
    plt.ylabel("Valor do erro")
    plt.xticks(rotation=0)
    plt.legend(title="Métricas")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    return resultTable, rankingTable

# Avaliação dos modelos
modelPredictions = {
    "Todas as variáveis": predictionAllVariables,
    "Forward Selection": predictionForwardSelection,
    "PCA (45%)": predictionPCA
}

resultTable, rankingTable = evaluateModel(
    yTest,
    modelPredictions
)

# Ao comparar ambos os modelos, podemos perceber que o modelo com as
# melhores métricas é o 2 (forward selection), isso acontece pois ele
# seleciona as variáveis que demonstram maior contribuiição para o de-
# sempenho preditivo do SVR. 
# Quando olhamos o modelo que contém todas as features percebemos uma 
# avaliação pior, muito provavelmente pela quantidade de features com 
# pouca influência na predição, muito provavelmente as multiplas regiões 
# geradas pelo One Hot Encoding.
#. Já o PCA tem um desempenho satisfatório, apesar de não ser o melhor, pois 
# ele consegue reduzir a dimensionalidade do problema ao criar features prin-
# cipais permitindo que o SVR trabalhasse com uma representação mais compacta
# das informações.


