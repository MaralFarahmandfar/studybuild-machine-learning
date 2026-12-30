"""Phase 5: evaluation helpers shared by all models."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             precision_recall_fscore_support)


def predict(model, loader):
    """Return (y_true, probabilities). The loader must not shuffle."""
    y_true, probs = [], []
    for x, y in loader:
        probs.append(np.asarray(model.predict_on_batch(x.numpy())))
        y_true.append(y.numpy())
    return np.concatenate(y_true), np.concatenate(probs)


def summary_metrics(y_true, y_pred):
    """Accuracy and macro-averaged precision, recall and F1."""
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "f1": f,
            "errors": int((y_true != y_pred).sum())}


def per_class(y_true, y_pred, names):
    rep = classification_report(y_true, y_pred, labels=range(len(names)), target_names=names,
                                output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T.loc[names]


def top_confusions(y_true, y_pred, names, k=5):
    wrong = y_true != y_pred
    pairs = pd.DataFrame({"true": np.array(names)[y_true[wrong]],
                          "predicted": np.array(names)[y_pred[wrong]]})
    return pairs.value_counts().head(k).rename("count").reset_index()


def save_confusion_matrix(y_true, y_pred, names, title, path):
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=range(len(names)),
                                            display_labels=names, normalize="true",
                                            values_format=".2f", cmap="Blues",
                                            xticks_rotation=45, ax=ax)
    ax.set_title(title)
    _save(fig, path)


def show_errors(y_true, probs, image_paths, names, title, path, n=12):
    """The n most confident wrong predictions."""
    y_pred = probs.argmax(1)
    wrong = np.where(y_true != y_pred)[0]
    wrong = wrong[np.argsort(-probs[wrong].max(1))][:n]
    fig, axes = plt.subplots(3, 4, figsize=(14, 11))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        with Image.open(image_paths[i]) as im:
            ax.imshow(np.asarray(im))
        ax.set_title(f"true: {names[y_true[i]]}\npred: {names[y_pred[i]]} ({probs[i].max():.0%})",
                     fontsize=9)
    fig.suptitle(title)
    _save(fig, path)


def replace_section(path, key, text):
    """Add or update one marked section of a Markdown file; the rest is kept."""
    path = Path(path)
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    start, end = f"<!-- {key}:start -->", f"<!-- {key}:end -->"
    block = f"{start}\n{text.strip()}\n{end}"
    if start in old and end in old:
        new = old.split(start)[0] + block + old.split(end, 1)[1]
    else:
        new = (old.rstrip() + "\n\n" if old else "") + block + "\n"
    path.write_text(new, encoding="utf-8")


def markdown_table(df):
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    rows = [list(df.columns), ["---"] * len(df.columns)] + [[fmt(v) for v in r] for r in df.itertuples(index=False)]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.show()
