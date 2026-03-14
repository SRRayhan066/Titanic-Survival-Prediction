import pandas as pd
from sklearn.preprocessing import StandardScaler

def engineer_features(df):
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    df['Sex'] = (df['Sex'] == 'male').astype(int)
    df['Embarked'] = pd.factorize(df['Embarked'])[0]
    
    scaler = StandardScaler()
    df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])
    
    return df
