#Importing Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans

from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix

#Loading data
df = pd.read_csv(
    r"C:\Users\YADVENDRA\Desktop\Local Government Directory (LGD) – Rural with PIN Code  (DATASET).csv"
)
print(df.head())
df.dropna(inplace=True)


#Label encoding
le = LabelEncoder()
for col in df.columns:
    df[col] = le.fit_transform(df[col])

# 1. LINEAR REGRESSION
X = df.drop("pincode", axis=1)
y = df["pincode"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)

print("Linear Regression MSE:", mean_squared_error(y_test, y_pred))
print("Linear Regression R2:", r2_score(y_test, y_pred))

# Scatter plot
plt.scatter(y_test, y_pred)
plt.title("Linear Regression")
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.show()

# COMMON CLASSIFICATION DATA
X = df.drop("districtNameEnglish", axis=1)
y = df["districtNameEnglish"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

# 2.DECISION TREE
dt = DecisionTreeClassifier()
dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)

print("Decision Tree Accuracy:", dt_acc)

sns.heatmap(confusion_matrix(y_test, dt_pred))
plt.title("Decision Tree CM")
plt.show()

# 3.LOGISTIC REGRESSION
# Scale data (needed for Logistic Regression)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25
)

# Logistic Regression
log = LogisticRegression(
    solver='saga',
    max_iter=5000
)

log.fit(X_train, y_train)

log_pred = log.predict(X_test)
log_acc = accuracy_score(y_test, log_pred)

print("Logistic Regression Accuracy:", log_acc)

sns.heatmap(confusion_matrix(y_test, log_pred))
plt.title("Logistic Regression CM")
plt.show()

# 4.SUPPORT VECTOR MACHINE
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.25)

svm = SVC()
svm.fit(X_train, y_train)

svm_pred = svm.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)

print("SVM Accuracy:", svm_acc)

sns.heatmap(confusion_matrix(y_test, svm_pred))
plt.title("SVM CM")
plt.show()

# 5.K-MEANS CLUSTERING
kmeans = KMeans(n_clusters=5)
df["Cluster"] = kmeans.fit_predict(df.drop("districtNameEnglish", axis=1))

plt.scatter(df["districtCode"], df["pincode"], c=df["Cluster"])
plt.title("K-Means Clustering")
plt.xlabel("District Code")
plt.ylabel("Pincode")
plt.show()

# MODEL COMPARISON
models = ["Decision Tree", "Logistic", "SVM"]
accuracy = [dt_acc, log_acc, svm_acc]

plt.bar(models, accuracy)
plt.title("Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()
