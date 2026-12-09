import pandas as pd
import matplotlib.pyplot as plt

csv_path = "resnet18_training_history.csv"
df = pd.read_csv(csv_path)

epochs = df["epoch"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(epochs, df["train_loss"], label="Train loss", marker="o")
ax1.plot(epochs, df["val_loss"], label="Val loss", marker="o")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.set_title("Loss vs Epoch")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(epochs, df["val_accuracy"], label="Val accuracy", marker="o")
ax2.plot(epochs, df["val_macro_f1"], label="Val macro-F1", marker="o")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Score")
ax2.set_title("Validation Accuracy & Macro-F1 vs Epoch")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle("ResNet18 from Scratch — Training Metrics")
plt.tight_layout()
plt.savefig("resnet18_metrics.png", dpi=150)
plt.show()

print("Saved plot to resnet18_metrics.png")
