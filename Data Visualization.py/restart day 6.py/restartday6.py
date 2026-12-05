import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer


sns.set_theme(style="whitegrid")

data = load_breast_cancer()

df = pd.DataFrame(data.data, columns=data.feature_names)

df['target'] = data.target


plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='target')
plt.title("Count of Malignant (0) vs Benign (1) Tumors")
plt.show()


plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x='mean radius', y='mean texture', hue='target')
plt.title("Radius vs Texture (Colored by Tumor Type)")
plt.show()


plt.figure(figsize=(8, 6))
corr = df.iloc[:, :5].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap (First 5 Features)")
plt.show()