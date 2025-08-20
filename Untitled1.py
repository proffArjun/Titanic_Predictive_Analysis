#!/usr/bin/env python
# coding: utf-8

# In[25]:



import pandas as pd
import matplotlib.pyplot as plt


df= pd.read_csv("titanic.csv")
df.head()
df. describe()
df.head()









# In[26]:


import pandas as pd
import matplotlib.pyplot as plt


df= pd.read_csv("titanic.csv")


#Handle missing values:

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

#remove dulpcates


df = df.drop_duplicates()

#filter data: passenger in first class

first_class = df[df["Pclass"]==1]
print("First Class Passengers: \n", first_class.head())


# In[27]:


#visualisations

import matplotlib.pyplot as plt
import seaborn as sns



#barchart: survival rate by class:


Survival_by_class = df.groupby("Pclass")["Survived"].mean()
Survival_by_class.plot(kind= "bar",color="skyblue")
plt.title("Survival Rate by class")
plt.ylabel("Survival Rate")
plt.show()


# In[28]:


#histogram: Age distribution:


sns.histplot(df["Age"],kde=True,bins=20,color="purple")
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequecy")
plt.show()


# In[29]:


#scatter plot:

plt.scatter(df["Age"],df["Fare"],alpha=0.5,color="green")
plt.title("Age vs Fare")
plt.xlabel("Age")
plt.ylabel("Fare")
plt.show()


# In[30]:


# Survival by Embarkation point
sns.countplot(x="Embarked", hue="Survived", data=df)
plt.title("Survival by Embarkation Port")
plt.show()


# In[31]:


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Handle missing values
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# Convert categorical to numeric
le = LabelEncoder()
df["Sex"] = le.fit_transform(df["Sex"])  # male=1, female=0
df["Embarked"] = le.fit_transform(df["Embarked"])

# Select features
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
X = df[features]
y = df["Survived"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# In[32]:


# Train a Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


# In[33]:


import numpy as np

importance = model.feature_importances_
for f, imp in zip(features, importance):
    print(f"{f}: {imp:.3f}")

sns.barplot(x=importance, y=features)
plt.title("Feature Importance for Survival Prediction")
plt.show()


# In[ ]:




