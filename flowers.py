import numpy as np
from sklearn.datasets import load_iris
from collections import Counter

# --- 1. Load and Prepare Data (NumPy) ---

# Load the Iris dataset from scikit-learn (it provides data as NumPy arrays)
iris = load_iris()
X = iris.data  # Features (Sepal Length, Sepal Width, Petal Length, Petal Width)
y = iris.target # Target (0: setosa, 1: versicolor, 2: virginica)
target_names = iris.target_names

print(f"Data shape (X): {X.shape}")
print(f"Target shape (y): {y.shape}")

# Randomly shuffle and split the data into training and testing sets
# We use NumPy's permutation for shuffling and slicing for splitting.
np.random.seed(42) # for reproducibility
p = np.random.permutation(len(X))
X_shuffled = X[p]
y_shuffled = y[p]

# Split: 80% train, 20% test
split_index = int(0.8 * len(X))
X_train, X_test = X_shuffled[:split_index], X_shuffled[split_index:]
y_train, y_test = y_shuffled[:split_index], y_shuffled[split_index:]

print(f"Train/Test split: {len(X_train)}/{len(X_test)} samples")
# 

# --- 2. K-Nearest Neighbors (KNN) Implementation with NumPy ---

def euclidean_distance(point1, point2):
    """
    Calculates the Euclidean distance between two NumPy arrays (vectors).
    Emphasis on NumPy's vectorized operations: np.sqrt, np.sum, and exponentiation.
    """
    return np.sqrt(np.sum((point1 - point2)**2))

def knn_predict(X_train, y_train, x_test_point, k=5):
    """
    Predicts the class of a single test point using KNN.
    """
    # Calculate distance from the test point to ALL training points
    # This involves a loop, but the distance calculation itself is NumPy-vectorized.
    distances = [euclidean_distance(x_train, x_test_point) for x_train in X_train]
    
    # Get the indices of the k nearest neighbors
    # np.argsort returns the indices that would sort an array.
    k_indices = np.argsort(distances)[:k]
    
    # Extract the labels of the k neighbors
    k_nearest_labels = y_train[k_indices]
    
    # Find the most common class label (majority vote)
    most_common = Counter(k_nearest_labels).most_common(1)
    return most_common[0][0]

# --- 3. Evaluate the Model (NumPy) ---

# Predict the class for all test samples
y_pred = np.array([knn_predict(X_train, y_train, x) for x in X_test])

# Calculate Accuracy (using NumPy for comparison and mean)
# (y_pred == y_test) creates a boolean NumPy array (True/False)
# np.mean treats True as 1 and False as 0, giving the accuracy.
accuracy = np.mean(y_pred == y_test)

print("\n--- Results ---")
print(f"True labels (Test): {y_test}")
print(f"Predicted labels:   {y_pred}")
print(f"Accuracy: {accuracy:.4f}")

# Example of a single prediction:
sample_index = 0
sample_features = X_test[sample_index]
predicted_class_index = y_pred[sample_index]
true_class_index = y_test[sample_index]

print("\n--- Example Prediction ---")
print(f"Sample Features: {sample_features}")
print(f"Predicted Species: {target_names[predicted_class_index]} (Index: {predicted_class_index})")
print(f"Actual Species: {target_names[true_class_index]} (Index: {true_class_index})")