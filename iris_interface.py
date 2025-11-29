# ---------------------- IMPORTS ----------------------
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ---------------------- GLOBALS ----------------------
iris = None
df = None
model = None
X_train = X_test = y_train = y_test = None

# ---------------------- FUNCTIONS ----------------------

def load_data():
    global iris, df
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df["species"] = iris.target
    df["species_name"] = df["species"].map({0:"setosa", 1:"versicolor", 2:"virginica"})
    
    messagebox.showinfo("Data Loaded", "Iris dataset loaded successfully!")
    preview_box.delete("1.0", tk.END)
    preview_box.insert(tk.END, df.head().to_string())
    

def visualize_data():
    if df is None:
        messagebox.showwarning("Warning", "Please load the dataset first!")
        return
    
    sns.pairplot(df, hue="species_name", palette=["red", "green", "blue"])
    plt.show()


def train_model():
    global model, X_train, X_test, y_train, y_test
    
    if iris is None:
        messagebox.showwarning("Warning", "Load the dataset first!")
        return
    
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)

    results = f"""
Model Accuracy: {acc:.2%}

Confusion Matrix:
{cm}
"""

    result_box.delete("1.0", tk.END)
    result_box.insert(tk.END, results)

    messagebox.showinfo("Model Trained", "KNN Model trained successfully!")


def predict_flower():
    if model is None:
        messagebox.showwarning("Warning", "Please train the model first!")
        return

    try:
        sl = float(entry_sepal_length.get())
        sw = float(entry_sepal_width.get())
        pl = float(entry_petal_length.get())
        pw = float(entry_petal_width.get())
    except ValueError:
        messagebox.showerror("Error", "Enter valid numeric values!")
        return

    sample = [[sl, sw, pl, pw]]
    prediction = model.predict(sample)[0]
    species = {0:"Setosa", 1:"Versicolor", 2:"Virginica"}[prediction]

    messagebox.showinfo("Prediction Result", f"Predicted Species: {species}")


# ---------------------- GUI SETUP ----------------------
root = tk.Tk()
root.title("Iris KNN Classifier - Interactive App")
root.geometry("900x600")
root.configure(bg="#e8f0fe")

title = tk.Label(root, text="🌸 Iris Flower Classification (KNN + Tkinter)", 
                 font=("Arial", 18, "bold"), bg="#e8f0fe")
title.pack(pady=10)

# Frame for buttons
button_frame = tk.Frame(root, bg="#e8f0fe")
button_frame.pack()

ttk.Button(button_frame, text="Load Dataset", command=load_data).grid(row=0, column=0, padx=10, pady=10)
ttk.Button(button_frame, text="Visualize Data", command=visualize_data).grid(row=0, column=1, padx=10, pady=10)
ttk.Button(button_frame, text="Train Model", command=train_model).grid(row=0, column=2, padx=10, pady=10)

# Preview Box
preview_label = tk.Label(root, text="Dataset Preview:", font=("Arial", 12, "bold"), bg="#e8f0fe")
preview_label.pack()
preview_box = tk.Text(root, height=8, width=100, bg="white", fg="black")
preview_box.pack(pady=5)

# Results Box
result_label = tk.Label(root, text="Model Results:", font=("Arial", 12, "bold"), bg="#e8f0fe")
result_label.pack()
result_box = tk.Text(root, height=6, width=100, bg="white", fg="black")
result_box.pack()

# Prediction section
predict_label = tk.Label(root, text="Enter Flower Measurements:", font=("Arial", 12, "bold"), bg="#e8f0fe")
predict_label.pack(pady=5)

form_frame = tk.Frame(root, bg="#e8f0fe")
form_frame.pack()

tk.Label(form_frame, text="Sepal Length:", bg="#e8f0fe").grid(row=0, column=0)
tk.Label(form_frame, text="Sepal Width:", bg="#e8f0fe").grid(row=1, column=0)
tk.Label(form_frame, text="Petal Length:", bg="#e8f0fe").grid(row=2, column=0)
tk.Label(form_frame, text="Petal Width:", bg="#e8f0fe").grid(row=3, column=0)

entry_sepal_length = tk.Entry(form_frame)
entry_sepal_width = tk.Entry(form_frame)
entry_petal_length = tk.Entry(form_frame)
entry_petal_width = tk.Entry(form_frame)

entry_sepal_length.grid(row=0, column=1, padx=5, pady=5)
entry_sepal_width.grid(row=1, column=1, padx=5, pady=5)
entry_petal_length.grid(row=2, column=1, padx=5, pady=5)
entry_petal_width.grid(row=3, column=1, padx=5, pady=5)

ttk.Button(root, text="Predict Species", command=predict_flower).pack(pady=10)

root.mainloop()
