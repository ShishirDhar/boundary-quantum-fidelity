import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("resnet18_training_history.csv")

epochs = df["epoch"]

fig, ax_loss = plt.subplots(figsize=(9, 5))

ax_loss.plot(epochs, df["train_loss"], marker="o", label="Train Loss", color="tab:red")
ax_loss.plot(epochs, df["val_loss"], marker="o", label="Val Loss", color="tab:orange")
ax_loss.set_xlabel("Epoch")
ax_loss.set_ylabel("Loss", color="tab:red")
ax_loss.tick_params(axis="y", labelcolor="tab:red")

ax_acc = ax_loss.twinx()
ax_acc.plot(epochs, df["val_accuracy"], marker="s", label="Val Accuracy", color="tab:green")
ax_acc.plot(epochs, df["val_macro_f1"], marker="s", label="Val Macro-F1", color="tab:purple")
ax_acc.set_ylabel("Score", color="tab:green")
ax_acc.tick_params(axis="y", labelcolor="tab:green")

lines1, labels1 = ax_loss.get_legend_handles_labels()
lines2, labels2 = ax_acc.get_legend_handles_labels()
ax_loss.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=9)

plt.title("ResNet18 Training History (HAM10000)")
plt.tight_layout()
plt.savefig("resnet18_training_history.png", dpi=150)
plt.show()
