# Import the necessary libraries
 
import pandas as pd 
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score,confusion_matrix

# Step 1
# Lets load the iris dataset
# Similar to an excel table with columns "Sepal Length", "Sepal Width", "Petal Length", "Petal Width""

def pretty_flowers():
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df["species"] = iris.target
    df["species_name"] = df["species"].map({0:"setosa", 1:"versicolor", 2:"virginica"})
    print("--------Data Loaded Successfully--------")
    print(df.head())
    return df,iris

df,iris  = pretty_flowers() 



# Step 2: Preparing the Data
# Split the data so that the model can do a 20% test and 80% train
# The number 42 is from the book "The Hitchhiker's Guide to the Galaxy" where 42 is the answer to life, the universe, and everything.

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3 : Create and Train the KNN Model
# Create the KNN model with k=9
# Fit the model with the training data

model = KNeighborsClassifier(n_neighbors=9)
print("-------------Training Model-------------")
model.fit(X_train, y_train)

# Step 4: Make Predictions and Evaluate the Model

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
cm = confusion_matrix(y_test, predictions)


print (f"------------Results-----------")
print(f"Model Accuracy: {accuracy:.2%}")
print("Confusion Matrix:")
print(cm)

# Step 5: Visualize the Data
# sns = seaborn
# Create pairplot to visualize the data
# hue(palette) can be any colour 
# Plot the graph using matplotlib   


print("\n--------Data Visualization--------")
sns.pairplot(df,hue="species_name",palette=["red","green","blue"])
plt.show()