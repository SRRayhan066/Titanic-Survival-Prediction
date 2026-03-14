from src.data_loader import load_data
from src.feature_engineering import engineer_features
from src.model import split_data, train_and_evaluate

df = load_data('data/Titanic-Dataset.csv')
df = engineer_features(df)

X = df[['Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 'FamilySize']]
y = df['Survived']

X_train, X_test, y_train, y_test = split_data(X, y)
train_and_evaluate(X_train, X_test, y_train, y_test)
