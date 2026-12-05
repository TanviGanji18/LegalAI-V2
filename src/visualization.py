"""
visualization.py

Plots training and validation accuracy/loss curves.
"""

import os
import pickle
import matplotlib.pyplot as plt


def plot_training_history():

    # -----------------------------
    # Load History
    # -----------------------------
    with open("models/history.pkl", "rb") as file:
        history = pickle.load(file)

    # Create output folder
    os.makedirs("outputs", exist_ok=True)

    # -----------------------------
    # Accuracy Plot
    # -----------------------------
    plt.figure(figsize=(8, 5))

    plt.plot(history["accuracy"], label="Training Accuracy")
    plt.plot(history["val_accuracy"], label="Validation Accuracy")

    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig("outputs/accuracy_curve.png")

    plt.close()

    # -----------------------------
    # Loss Plot
    # -----------------------------
    plt.figure(figsize=(8, 5))

    plt.plot(history["loss"], label="Training Loss")
    plt.plot(history["val_loss"], label="Validation Loss")

    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig("outputs/loss_curve.png")

    plt.close()

    print("=" * 50)
    print("Visualization Completed")
    print("=" * 50)
    print("Saved:")
    print("outputs/accuracy_curve.png")
    print("outputs/loss_curve.png")


if __name__ == "__main__":

    plot_training_history()