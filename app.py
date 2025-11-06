import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

df = pd.read_csv('loan_approval_dataset.csv')

print(df.head())
print(df.isnull().sum())
print(df.describe())
print(df.info())
print(df.columns)

#Выведем статистику одобрения кредита для людей у которых есть образование и у которых нет
plt.figure(figsize=(15,5))
sns.countplot(x=' education',hue=' loan_status', data = df)
plt.xlabel('Образование')
plt.ylabel('Количество кредитов')
plt.show()

#Выведем статистику одобрения кредита самозанятым и не самозанятым
plt.figure(figsize=(15,5))
sns.countplot(x=' self_employed',hue=' loan_status', data = df)
plt.xlabel('Статус самозанятости')
plt.ylabel('Количество кредитов')
plt.show()


#Выведем статистику одобрения кредитов людям с детьми на иждивении
plt.figure(figsize=(15,5))
sns.countplot(x=' no_of_dependents',hue=' loan_status', data = df)
plt.xlabel('Количество детей на иждевении')
plt.ylabel('Количество кредитов')
plt.show()

#Выведем статистику количества одобренных кредит и нет
df_status = df.value_counts(' loan_status').reset_index()
plt.figure(figsize=(10,5))
sns.barplot(data = df_status, x= ' loan_status', y='count')
plt.show()

#А теперь давайте построим общую корреляционную табличку, но для более точной информации преобразуем категориальные данные в числовые и удалим ID занимателя
le= LabelEncoder()
df[' education']= le.fit_transform(df[' education'])
df[' self_employed'] = le.fit_transform(df[' self_employed'])
df[' loan_status'] = le.fit_transform(df[' loan_status'])
df[' loan_status'] = [1 - value for value in df[' loan_status']] # преобразуем где 1 это одобрено а 0 нет
df[' self_employed'] = [1 - value for value in df[' self_employed']]#преобразуем где 1 это самозанятый а 0 нет
df[' education'] = [1 - value for value in df[' education']]#перобразуем где 0 это без образования а 1 с образованием
df = df.drop(columns= 'loan_id')
print(df.head(10))

df_corr = df.corr()
plt.figure(figsize=(20,20))
sns.heatmap(df_corr, annot=True, linewidths=1.3)
plt.show()


X = df.drop(' loan_status', axis=1)
y = df[' loan_status']
X_train, X_test, y_train,y_test = train_test_split(X,y, test_size=0.2, random_state=42)
x_train, x_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

model = XGBClassifier()
model.fit(x_train, y_train)

#Определяем точность модели на валидационном наборе
y_pred_val = model.predict(x_val)
acc_val = accuracy_score(y_val, y_pred_val)
print(f"Точность модели на валидационном наборе {acc_val:.2f}")

#Определяем точность модели на тестовом наборе
y_pred_test = model.predict(X_test)
acc_test = accuracy_score(y_test, y_pred_test)
print(f"Точность модели на тестовом наборе {acc_test:.2f}")


matrix = confusion_matrix(y_test, y_pred_test)
plt.figure()
sns.heatmap(matrix, annot=True,fmt='d',xticklabels=['Не одобрен', 'Одобрен'], yticklabels=['Не одобрен','Одобрен'])
plt.xlabel('Предсказанные значения')
plt.ylabel('Истинные значения')
plt.title('Матрица предсказаний(Confusion Matrix)')
plt.show()