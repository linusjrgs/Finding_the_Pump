"""Small plotting helpers used in several notebooks."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


def plot_confusion(y_true, y_pred, classes, title=None):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)), normalize="true")
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    plt.xticks(range(len(classes)), classes, rotation=45)
    plt.yticks(range(len(classes)), classes)
    plt.xlabel("predicted"); plt.ylabel("true")
    for i in range(len(classes)):
        for j in range(len(classes)):
            plt.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8)
    if title:
        plt.title(title)
    plt.colorbar(); plt.tight_layout(); plt.show()


def plot_grid(maps, titles=None, ncols=8, cmap="gray", size=2):
    n = len(maps)
    nrows = int(np.ceil(n / ncols))
    fig, ax = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows), squeeze=False)
    for k, a in enumerate(ax.flat):
        a.axis("off")
        if k < n:
            a.imshow(maps[k], cmap=cmap)
            if titles is not None:
                a.set_title(titles[k], fontsize=8)
    plt.tight_layout(); plt.show()
