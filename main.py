from src.data_loader import load_data
from src.feature_engineering import engineer_features

df = load_data('data/Titanic-Dataset.csv')
df = engineer_features(df)

X = df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'FamilySize', 'IsAlone']]
y = df['Survived']

print("Features shape:", X.shape)
print("Target shape:", y.shape)
