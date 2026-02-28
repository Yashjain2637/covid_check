import pandas as pd
import numpy as np
import pymysql
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# ------------------ MySQL Connection ------------------
conn = pymysql.connect(
    host="localhost",
    user="root",
    password="1234",
    database="machine_learning"
)

query = "SELECT * FROM covid"
df = pd.read_sql(query, conn)
conn.close()

print(df.head())

# ------------------ Data Preprocessing ------------------

# Check missing values
# print(df.isnull().sum())

# Label Encoding
le = LabelEncoder()

categorical_cols = ['gender', 'cough', 'city', 'has_covid']
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# ------------------ Train Test Split ------------------

X = df.drop(columns=['has_covid'])
y = df['has_covid']

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------ Model Training ------------------

model = LogisticRegression()
model.fit(x_train, y_train)

# ------------------ Save Model ------------------

joblib.dump(model, "ls_model.pkl")
print("✅ Model saved as ls_model.pkl")