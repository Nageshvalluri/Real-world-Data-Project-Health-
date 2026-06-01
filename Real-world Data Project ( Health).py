#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# In[4]:


import pandas as pd

df = pd.read_csv(r"D:\health-outcomes.csv", encoding="latin1")

print(df.head())
print(df.shape)


# In[5]:


print(df.info())
print(df.describe())
print(df.isnull().sum())


# In[7]:


df.drop_duplicates(inplace=True)


# In[8]:


for col in df.columns:
    if df[col].dtype == 'object':
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        df[col].fillna(df[col].mean(), inplace=True)


# In[9]:


print(df.columns)


# In[10]:


num_cols = df.select_dtypes(include=np.number).columns

df[num_cols].hist(figsize=(12,8), bins=20, color='skyblue')
plt.suptitle("Distribution of Numerical Features")
plt.show()


# In[11]:


plt.figure(figsize=(10,6))
sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()


# In[12]:


cat_cols = df.select_dtypes(include='object').columns

if len(cat_cols) > 0:
    plt.figure(figsize=(10,5))
    df[cat_cols[0]].value_counts().head(10).plot(kind='bar', color='green')
    plt.title("Category Distribution")
    plt.xticks(rotation=45)
    plt.show()


# In[13]:


plt.figure(figsize=(10,5))
sns.boxplot(data=df[num_cols])
plt.xticks(rotation=45)
plt.title("Outlier Detection")
plt.show()


# In[14]:


print("\n📊 KEY INSIGHTS")

print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

print("\nMost correlated feature pair:")
corr = df[num_cols].corr()
print(corr.unstack().sort_values(ascending=False).drop_duplicates().head(3))

if len(cat_cols) > 0:
    print("\nMost frequent category:")
    print(df[cat_cols[0]].value_counts().idxmax())


# In[16]:


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# Copy dataset
df_ml = df.copy()

# Encode categorical columns
le = LabelEncoder()
for col in df_ml.columns:
    if df_ml[col].dtype == 'object':
        df_ml[col] = le.fit_transform(df_ml[col])

# Features and target (last column assumed target)
X = df_ml.iloc[:, :-1]
y = df_ml.iloc[:, -1]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))


# In[ ]:




