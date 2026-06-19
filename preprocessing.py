import pandas as pd

def preprocess_data(filepath):
    df = pd.read_csv(filepath)
    df = df.dropna()

    # Binary classification: BENIGN = 0, ATTACK = 1
    df['Label'] = df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)

    return df
