import pandas as pd
from sklearn.preprocessing import StandardScaler

def engineer_features(df):
    df['Age'].fillna(df['Age'].median(), inplace=True)
    df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
    
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    df['Sex'] = (df['Sex'] == 'male').astype(int)
    df['Embarked'] = pd.factorize(df['Embarked'])[0]
    
    scaler = StandardScaler()
    df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])
    
    return df
