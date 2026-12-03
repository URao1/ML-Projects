import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

import joblib


df = pd.read_csv("C:/Utkarsha/itsMe/MBA/Assignment-3/Project/Crop_recommendation.csv")

X = df.drop("label", axis=1)
Y = df["label"]

X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=0.2, random_state= 42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train,Y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(Y_test,predictions)
print("Accuracy : ", accuracy)

probabilities = model.predict_proba(X_test.iloc[[0]])
classes = model.classes_
result = list(zip(classes,probabilities[0]))
result = sorted(result,key=lambda X: X[1], reverse=True)

# for crop, prob in result[:5]:
#     print(f"{crop}:{prob*100:.2f}%")

Y_pred = model.predict(X_test)
print("classification_report :\r\n", classification_report(Y_test, Y_pred))

importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print(importance)
print(X.columns)

# '''A sample farmer input was provided to the trained Random Forest model. Based on soil nutrients and environmental conditions, the model recommended Jute as the most suitable crop. This demonstrates the practical applicability of the proposed system in supporting crop selection decisions.'''
sample = [[50, 50, 40, 30, 20, 6.5, 200]]
prediction = model.predict(sample)
print("Recommended Crop:", prediction[0])

# '''The trained Random Forest model generated Top-5 crop recommendations based on soil and climatic parameters. Kidneybeans received the highest recommendation score (35%), followed by Chickpea, Pigeonpeas, Mango, and Papaya. Providing multiple crop options offers flexibility to farmers and supports informed decision-making.'''
probabilities = model.predict_proba(sample)[0]
print("Predicted crop : ")
for crop, prob in sorted(
        zip(model.classes_, probabilities),
        key=lambda x: x[1],
        reverse=True)[:5]:
   
    print(f"{crop}: {prob*100:.2f}%")

print(df.columns)

#GRAPH SHOWING IMPORTANT FACTORS

# importance_sorted = importance.sort_values(
#     by='Importance'
# )

# ax = importance_sorted.plot(
#     x='Feature',
#     y='Importance',
#     kind='barh',
#     legend=False,
#     figsize=(8,5)
# )

# for i, value in enumerate(importance_sorted['Importance']):
#     ax.text(
#         value + 0.002,
#         i,
#         f"{value*100:.1f}%",
#         va='center'
#     )

# plt.title('Feature Importance (%)')
# plt.xlabel('Importance Score')
# plt.ylabel('Feature')
# plt.tight_layout()
# plt.show()

#CONFUSION MATRIX 


# Y_pred = model.predict(X_test)

# cm = confusion_matrix(Y_test, Y_pred)

# # Hide zeros
# labels = np.where(cm == 0, "", cm)

# plt.figure(figsize=(12, 10))
# sns.heatmap(
#     cm,
#     annot=labels,
#     fmt="",
#     cmap="Blues",
#     xticklabels=model.classes_,
#     yticklabels=model.classes_
# )

# plt.title("Confusion Matrix")
# plt.xlabel("Predicted")
# plt.ylabel("Actual")

# plt.xticks(rotation=90)
# plt.yticks(rotation=0)

# plt.tight_layout()
# plt.show()


joblib.dump(model, "crop_model.pkl")
print("Model saved successfully!")