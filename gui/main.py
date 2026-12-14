
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import joblib

from gui_part_a import CarTab
from gui_part_b import ImageTab
from gui_part_c import TextTab

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

REGRESSION_FILE = "regression_models.pkl"
IMAGE_FILE = "image_models.pkl"
TEXT_FILE = "classification_models.pkl"


def load_bundle(filename):
    path = MODELS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(path)
    return joblib.load(path)


def make_tab(notebook, tab_class, filename, hint):

    try:
        bundle = load_bundle(filename)
        return tab_class(notebook, bundle)
    except FileNotFoundError:
        msg = f"models/{filename} was not found.\n\n{hint}"
    except Exception as e:
        msg = f"Could not load models/{filename}:\n\n{e}"
    frame = ttk.Frame(notebook, padding=20)
    ttk.Label(frame, text=msg, foreground="firebrick", wraplength=680, justify="left").pack(anchor="w")
    return frame


def main():
    root = tk.Tk()
    root.title("Machine Learning Project")
    root.geometry("900x760")
    root.minsize(700, 600)

    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True, padx=10, pady=10)

    nb.add(make_tab(nb, CarTab, REGRESSION_FILE,
                    "Run numeric_part_a.ipynb to the end (last cell saves it)."),
           text="A · Car price")
    nb.add(make_tab(nb, ImageTab, IMAGE_FILE,
                    "Finish the Part B notebook and save it as described in the README."),
           text="B · Image")
    nb.add(make_tab(nb, TextTab, TEXT_FILE,
                    "Run text_classification_part_c.ipynb to the end "
                    "(last cell saves classification_models.pkl)."),
           text="C · Arabic text")

    root.mainloop()


if __name__ == "__main__":
    main()