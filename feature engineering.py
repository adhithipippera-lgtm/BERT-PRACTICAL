from sklearn.preprocessing import StandardScaler

def engineer_features(df):
    X = df.drop('Label', axis=1)
    y = df['Label']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y
