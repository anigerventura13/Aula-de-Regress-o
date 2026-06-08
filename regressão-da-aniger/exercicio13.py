import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("="*50)
print("REGRESSÃO COM DATASET ADULT11.CSV")
print("="*50)

# ============================================
# 2. CARREGAR E PREPARAR OS DADOS
# ============================================

# Carregar o dataset
df = pd.read_csv("adult11.csv")

print("\n📊 Primeiras linhas do dataset:")
print(df.head())

# Selecionar APENAS colunas numéricas (para regressão)
# Vamos prever a idade (age) com base nas outras variáveis numéricas
numeric_cols = ['age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']
df_numeric = df[numeric_cols].dropna()

# Definir X (features) e y (alvo - vamos prever a idade)
X = df_numeric.drop('age', axis=1)
y = df_numeric['age']

print(f"\n📈 Shape dos dados: {X.shape}")
print(f"Features usadas: {list(X.columns)}")
print(f"Variável alvo: age (idade)")

# Dividir em treino (80%) e teste (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalizar os dados (necessário para Regressão Linear e KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n✅ Dados preparados: {X_train.shape[0]} amostras para treino, {X_test.shape[0]} para teste")

# ============================================
# 3. EXERCÍCIO 1 - REGRESSÃO LINEAR
# ============================================

print("\n" + "="*50)
print("EXERCÍCIO 1 - REGRESSÃO LINEAR MÚLTIPLA")
print("="*50)

# Criar e treinar o modelo
modelo_lr = LinearRegression()
modelo_lr.fit(X_train_scaled, y_train)

# Fazer previsões
y_pred_lr = modelo_lr.predict(X_test_scaled)

# Calcular métricas
mae = mean_absolute_error(y_test, y_pred_lr)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_lr))
r2 = r2_score(y_test, y_pred_lr)

print(f"\n📊 Métricas do modelo:")
print(f"MAE (Erro Absoluto Médio): {mae:.2f} anos")
print(f"RMSE (Raiz do Erro Quadrático): {rmse:.2f} anos")
print(f"R² (Coeficiente de determinação): {r2:.3f}")

print(f"\n📐 Coeficientes do modelo (importância de cada feature):")
print(f"Intercepto: {modelo_lr.intercept_:.2f}")
for nome_feature, coef in zip(X.columns, modelo_lr.coef_):
    print(f"  {nome_feature}: {coef:.3f}")

# ============================================
# 4. EXERCÍCIO 2 - COMPARAÇÃO DOS MODELOS
# ============================================

print("\n" + "="*50)
print("EXERCÍCIO 2 - COMPARAÇÃO: Regressão Linear vs Árvore vs Random Forest")
print("="*50)

# 4.1 ÁRVORE DE DECISÃO
print("\n🌳 Treinando Árvore de Decisão...")
modelo_dt = DecisionTreeRegressor(max_depth=5, random_state=42)
modelo_dt.fit(X_train, y_train)  # Não precisa normalizar!
y_pred_dt = modelo_dt.predict(X_test)
r2_dt = r2_score(y_test, y_pred_dt)

print(f"✅ Árvore de Decisão - R²: {r2_dt:.3f}")

# 4.2 RANDOM FOREST
print("\n🌲 Treinando Random Forest...")
modelo_rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
modelo_rf.fit(X_train, y_train)  # Não precisa normalizar!
y_pred_rf = modelo_rf.predict(X_test)
r2_rf = r2_score(y_test, y_pred_rf)

print(f"✅ Random Forest - R²: {r2_rf:.3f}")

# 4.3 COMPARAÇÃO FINAL
print("\n📊 COMPARAÇÃO DOS R²:")
print(f"  Regressão Linear:  {r2:.3f}")
print(f"  Árvore de Decisão: {r2_dt:.3f}")
print(f"  Random Forest:     {r2_rf:.3f}")

# Qual foi o melhor?
melhor_modelo = "Regressão Linear" if r2 > r2_dt and r2 > r2_rf else ("Random Forest" if r2_rf > r2_dt else "Árvore de Decisão")
print(f"\n🏆 MELHOR MODELO: {melhor_modelo}")

# Por quê? (explicação automática)
if melhor_modelo == "Random Forest":
    print("✅ Motivo: Random Forest combina várias árvores, reduzindo overfitting e capturando padrões complexos.")
elif melhor_modelo == "Árvore de Decisão":
    print("✅ Motivo: Árvore isolada conseguiu capturar bem os padrões com profundidade limitada.")
else:
    print("✅ Motivo: Relação entre features e idade é aproximadamente linear, então Regressão Linear funciona bem.")

# ============================================
# 5. EXERCÍCIO 3 - OVERFITTING NA ÁRVORE
# ============================================

print("\n" + "="*50)
print("EXERCÍCIO 3 - ANALISANDO OVERFITTING NA ÁRVORE DE DECISÃO")
print("="*50)

train_scores = []
test_scores = []
profundidades = range(1, 16)

print("\n🔍 Testando profundidades de 1 a 15...")

for profundidade in profundidades:
    arvore = DecisionTreeRegressor(max_depth=profundidade, random_state=42)
    arvore.fit(X_train, y_train)
    
    r2_treino = arvore.score(X_train, y_train)
    r2_teste = arvore.score(X_test, y_test)
    
    train_scores.append(r2_treino)
    test_scores.append(r2_teste)
    
    print(f"Profundidade {profundidade:2d} → R² Treino: {r2_treino:.3f} | R² Teste: {r2_teste:.3f}")

# Identificar onde começa o overfitting
overfit_inicio = None
for i in range(1, len(test_scores)):
    if test_scores[i] < test_scores[i-1] and test_scores[i] < test_scores[i-1] - 0.01:
        overfit_inicio = profundidades[i]
        break

if overfit_inicio:
    print(f"\n⚠️ OVERFITTING começa a partir da profundidade {overfit_inicio}!")
    print(f"   Antes disso, o modelo generaliza bem. Depois, ele decora os dados de treino.")
else:
    print("\n⚠️ Não houve overfitting claro neste range, mas o R² de teste pode ter estagnado.")

# Plot do gráfico
plt.figure(figsize=(10, 6))
plt.plot(profundidades, train_scores, 'o-', label='R² no TREINO', linewidth=2, markersize=8)
plt.plot(profundidades, test_scores, 's-', label='R² no TESTE', linewidth=2, markersize=8)
plt.xlabel('Profundidade Máxima da Árvore', fontsize=12)
plt.ylabel('R² (Coeficiente de Determinação)', fontsize=12)
plt.title('Overfitting na Árvore de Decisão', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

# Marcar região de overfitting
if overfit_inicio:
    plt.axvline(x=overfit_inicio, color='red', linestyle='--', alpha=0.7, label=f'Overfitting a partir de {overfit_inicio}')
    plt.legend(fontsize=11)

plt.tight_layout()
plt.show()

print("\n💡 INTERPRETAÇÃO:")
print("  - R² de TREINO aumenta sempre com a profundidade (decorando os dados)")
print("  - R² de TESTE sobe até um ponto e depois cai (não generaliza mais)")
print("  - O ponto onde o teste para de subir é onde começa o OVERFITTING")

# ============================================
# 6. EXERCÍCIO 4 - PIPELINE COM KNN (BÔNUS)
# ============================================

print("\n" + "="*50)
print("EXERCÍCIO 4 (BÔNUS) - PIPELINE COM KNN E CROSS-VALIDATION")
print("="*50)

# Criar pipeline com StandardScaler + KNN
knn_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', KNeighborsRegressor())
])

print("\n🔍 Testando diferentes valores de K (vizinhos) com cross-validation...")

k_values = range(1, 21)
k_scores = []

for k in k_values:
    knn_pipeline.set_params(knn__n_neighbors=k)
    # Cross-validation com 5 folds
    scores = cross_val_score(knn_pipeline, X, y, cv=5, scoring='r2')
    k_scores.append(scores.mean())
    print(f"K = {k:2d} → R² médio (cross-validation): {scores.mean():.4f}")

# Encontrar o melhor K
melhor_k = k_values[k_scores.index(max(k_scores))]
print(f"\n🏆 MELHOR K = {melhor_k} com R² médio = {max(k_scores):.4f}")

# Plot do gráfico do KNN
plt.figure(figsize=(10, 6))
plt.plot(k_values, k_scores, 'o-', color='green', linewidth=2, markersize=8)
plt.xlabel('Número de Vizinhos (K)', fontsize=12)
plt.ylabel('R² Médio (Cross-Validation)', fontsize=12)
plt.title('Desempenho do KNN com diferentes valores de K', fontsize=14)
plt.grid(True, alpha=0.3)
plt.axvline(x=melhor_k, color='red', linestyle='--', alpha=0.7, label=f'Melhor K = {melhor_k}')
plt.legend(fontsize=11)
plt.tight_layout()
plt.show()

# Treinar modelo final com o melhor K
knn_pipeline.set_params(knn__n_neighbors=melhor_k)
knn_pipeline.fit(X_train, y_train)
y_pred_knn = knn_pipeline.predict(X_test)
r2_knn = r2_score(y_test, y_pred_knn)

print(f"\n✅ KNN com K={melhor_k} → R² no teste: {r2_knn:.3f}")

# ============================================
# 7. RESUMO FINAL
# ============================================

print("\n" + "="*50)
print("RESUMO FINAL - COMPARAÇÃO DE TODOS OS MODELOS")
print("="*50)

resumo = pd.DataFrame({
    'Modelo': ['Regressão Linear', 'Árvore de Decisão', 'Random Forest', 'KNN'],
    'R² no Teste': [r2, r2_dt, r2_rf, r2_knn],
    'Precisa Normalizar?': ['Sim', 'Não', 'Não', 'Sim'],
    'Interpretabilidade': ['Alta', 'Alta', 'Baixa', 'Média']
})

print(resumo.to_string(index=False))

print("\n" + "="*50)
print("🎉 FIM DOS EXERCÍCIOS!")
print("="*50)
