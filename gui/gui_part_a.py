
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np

TITLE_FONT = ("Segoe UI", 13, "bold")


def _num(value, fallback):
    if value is None or str(value).strip() == "":
        return float(fallback)

    try:
        number = float(value)
    except (ValueError, TypeError):
        raise ValueError("Please enter valid numerical values.")

    if not np.isfinite(number):
        raise ValueError("Numerical values must be finite.")

    return number


def _integer(value, label):
    number = _num(value, None)

    if number != int(number):
        raise ValueError(f"'{label}' must be an integer.")

    return int(number)


def build_car_row(b, inp):
    med = b["median_values"]

    year = _integer(inp["year"], "Manufacturing year")

    if not 1980 <= year <= b["reference_year"]:
        raise ValueError(
            f"Manufacturing year must be between 1980 and {b['reference_year']}."
        )

    km_driven = _integer(inp["km_driven"], "Kilometres driven")

    if not 0 <= km_driven <= 1_000_000:
        raise ValueError("Kilometres driven must be between 0 and 1,000,000.")

    seats = _integer(inp["seats"], "Seats")

    if not 2 <= seats <= 14:
        raise ValueError("Seats must be between 2 and 14.")

    mileage = _num(inp.get("mileage"), med["mileage"])
    engine = _num(inp.get("engine"), med["engine"])
    max_power = _num(inp.get("max_power"), med["max_power"])
    torque_nm = _num(inp.get("torque_nm"), med["torque_nm"])
    rpm_min = _num(inp.get("rpm_min"), med["rpm_min"])
    rpm_max = _num(inp.get("rpm_max"), med["rpm_max"])

    if mileage == 0:
        mileage = med["mileage"]

    if max_power == 0:
        max_power = med["max_power"]

    ranges = {
        "Mileage": (mileage, 0, 50),
        "Engine": (engine, 500, 6000),
        "Max power": (max_power, 0, 700),
        "Torque": (torque_nm, 30, 1000),
        "Torque RPM (min)": (rpm_min, 500, 8000),
        "Torque RPM (max)": (rpm_max, 500, 8000),
    }

    for label, (value, lower, upper) in ranges.items():
        if not lower <= value <= upper:
            raise ValueError(
                f"{label} must be between {lower} and {upper}."
            )

    if rpm_min > rpm_max:
        raise ValueError("Minimum torque RPM cannot exceed maximum torque RPM.")

    if inp["brand"] not in b["frequent_brands"] and inp["brand"] != "Other":
        brand = "Other"
    else:
        brand = inp["brand"]

    if inp["fuel"] not in b["fuel_options"]:
        raise ValueError("Invalid fuel type.")

    if inp["seller_type"] not in b["seller_type_options"]:
        raise ValueError("Invalid seller type.")

    if inp["owner"] not in b["owner_mapping"]:
        raise ValueError("Invalid owner type.")

    if inp["transmission"] not in ["Manual", "Automatic"]:
        raise ValueError("Invalid transmission type.")

    if inp["mileage_unit"] not in ["kmpl", "km/kg"]:
        raise ValueError("Invalid mileage unit.")

    values = {
        "car_age": b["reference_year"] - year,
        "km_driven": km_driven,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "torque_nm": torque_nm,
        "rpm_min": rpm_min,
        "rpm_max": rpm_max,
        "owner": b["owner_mapping"][inp["owner"]],
        "seats": seats,
    }

    for col in b["numeric_features"]:
        values[col] = (
            values[col] - b["mean"][col]
        ) / b["std"][col]

    values["transmission"] = int(
        inp["transmission"] == "Automatic"
    )

    values["mileage_unit"] = int(
        inp["mileage_unit"] == "km/kg"
    )

    onehot = {
        f"fuel_{inp['fuel']}": 1,
        f"seller_type_{inp['seller_type']}": 1,
        f"brand_{brand}": 1,
    }

    row = [
        values.get(col, onehot.get(col, 0))
        for col in b["feature_columns"]
    ]

    return np.array(row, dtype=float).reshape(1, -1)


def predict_price(b, inp):
    x = build_car_row(b, inp)

    log_preds = {
        "Linear Regression from scratch (GD)":
            float(x[0] @ b["custom_lr_weights"] + b["custom_lr_bias"]),

        "Scikit-learn Linear Regression":
            float(b["sklearn_lr"].predict(x)[0]),

        f"KNN (K={b['best_k']})":
            float(b["knn"].predict(x)[0]),
    }

    predictions = {}

    for name, value in log_preds.items():
        if not np.isfinite(value):
            raise ValueError(f"{name} returned an invalid prediction.")

        price = float(np.expm1(value))

        if not np.isfinite(price):
            raise ValueError(f"{name} returned an invalid price.")

        predictions[name] = max(price, 0.0)

    return predictions


class CarTab(ttk.Frame):
    def __init__(self, parent, bundle):
        super().__init__(parent, padding=12)

        self.b = bundle
        b = bundle
        med = b["median_values"]
        self.vars = {}

        self.columnconfigure((1, 3), weight=1)
        self.rowconfigure(8, weight=1)

        ttk.Label(
            self,
            text="Predict a used car's selling price",
            font=TITLE_FONT
        ).grid(
            row=0,
            column=0,
            columnspan=4,
            sticky="w",
            pady=(0, 10)
        )

        fuels = list(b["fuel_options"])

        fields = [
            ("Brand", "brand", "combo",
             sorted(b["frequent_brands"]) + ["Other"], "Other"),

            ("Manufacturing year", "year", "spin",
             (1980, b["reference_year"], 1), 2015),

            ("Fuel", "fuel", "combo",
             fuels, "Petrol" if "Petrol" in fuels else fuels[0]),

            ("Transmission", "transmission", "combo",
             ["Manual", "Automatic"], "Manual"),

            ("Seller type", "seller_type", "combo",
             list(b["seller_type_options"]),
             list(b["seller_type_options"])[0]),

            ("Owner", "owner", "combo",
             list(b["owner_mapping"]),
             list(b["owner_mapping"])[0]),

            ("Kilometres driven", "km_driven", "spin",
             (0, 1_000_000, 1000), 60000),

            ("Seats", "seats", "spin",
             (2, 14, 1), int(b["seats_mode"])),
        ]

        self._build_grid(self, fields, start_row=1)

        box = ttk.LabelFrame(
            self,
            text="Engine details (optional - typical values are pre-filled)",
            padding=8
        )

        box.grid(
            row=6,
            column=0,
            columnspan=4,
            sticky="ew",
            pady=(12, 0)
        )

        engine_fields = [
            ("Mileage", "mileage", "spin",
             (0, 50, 0.5), float(med["mileage"])),

            ("Mileage unit", "mileage_unit", "combo",
             ["kmpl", "km/kg"], "kmpl"),

            ("Engine (CC)", "engine", "spin",
             (500, 6000, 50), float(med["engine"])),

            ("Max power (bhp)", "max_power", "spin",
             (20, 700, 5), float(med["max_power"])),

            ("Torque (Nm)", "torque_nm", "spin",
             (30, 1000, 5), float(med["torque_nm"])),

            ("Torque RPM (min)", "rpm_min", "spin",
             (500, 8000, 100), float(med["rpm_min"])),

            ("Torque RPM (max)", "rpm_max", "spin",
             (500, 8000, 100), float(med["rpm_max"])),
        ]

        self._build_grid(box, engine_fields, start_row=0)

        ttk.Button(
            self,
            text="Predict price",
            command=self.predict
        ).grid(
            row=7,
            column=0,
            columnspan=4,
            sticky="ew",
            pady=14,
            ipady=4
        )

        self.result_box = ttk.LabelFrame(
            self,
            text="Predictions",
            padding=8
        )

        self.result_box.grid(
            row=8,
            column=0,
            columnspan=4,
            sticky="nsew"
        )

        self.result_box.columnconfigure(1, weight=1)

        self.note = ttk.Label(
            self,
            text="",
            foreground="gray",
            justify="left"
        )

        self.note.grid(
            row=9,
            column=0,
            columnspan=4,
            sticky="w",
            pady=(8, 0)
        )

        self.bind(
            "<Configure>",
            lambda e: self.note.config(
                wraplength=max(200, e.width - 40)
            ) if e.widget is self else None
        )

    def _build_grid(self, parent, fields, start_row):
        parent.columnconfigure((1, 3), weight=1)

        for i, (label, key, kind, opts, default) in enumerate(fields):
            row = start_row + i // 2
            col = (i % 2) * 2

            ttk.Label(
                parent,
                text=label
            ).grid(
                row=row,
                column=col,
                sticky="w",
                padx=(0, 8),
                pady=4
            )

            var = tk.StringVar(value=str(default))
            self.vars[key] = (label, var)

            if kind == "combo":
                widget = ttk.Combobox(
                    parent,
                    textvariable=var,
                    values=opts,
                    state="readonly",
                    width=12
                )
            else:
                lo, hi, step = opts

                widget = ttk.Spinbox(
                    parent,
                    from_=lo,
                    to=hi,
                    increment=step,
                    textvariable=var,
                    width=12
                )

            widget.grid(
                row=row,
                column=col + 1,
                sticky="ew",
                padx=(0, 20 if col == 0 else 0),
                pady=4
            )

    def _get(self, key, number=False):
        label, var = self.vars[key]
        value = var.get().strip()

        if not number:
            return value

        if not value:
            return None

        try:
            number_value = float(value)
        except ValueError:
            raise ValueError(f"'{label}' must be a number.")

        if not np.isfinite(number_value):
            raise ValueError(f"'{label}' must be a finite number.")

        return number_value

    def predict(self):
        try:
            year = self._get("year", number=True)

            if year is None:
                raise ValueError("Manufacturing year is required.")

            inp = {
                "brand": self._get("brand"),
                "year": year,
                "fuel": self._get("fuel"),
                "transmission": self._get("transmission"),
                "seller_type": self._get("seller_type"),
                "owner": self._get("owner"),
                "km_driven": self._get("km_driven", number=True),
                "seats": self._get("seats", number=True),
                "mileage": self._get("mileage", number=True),
                "mileage_unit": self._get("mileage_unit"),
                "engine": self._get("engine", number=True),
                "max_power": self._get("max_power", number=True),
                "torque_nm": self._get("torque_nm", number=True),
                "rpm_min": self._get("rpm_min", number=True),
                "rpm_max": self._get("rpm_max", number=True),
            }

            if inp["km_driven"] is None:
                raise ValueError("Kilometres driven is required.")

            if inp["seats"] is None:
                raise ValueError("Seats is required.")

            preds = predict_price(self.b, inp)

        except Exception as e:
            messagebox.showerror("Prediction failed", str(e))
            return

        best = self.b["best_overall_model"]

        for widget in self.result_box.winfo_children():
            widget.destroy()

        for i, (name, price) in enumerate(preds.items()):
            status = " (the best)" if name == best else ""

            ttk.Label(
                self.result_box,
                text=name + status
            ).grid(
                row=i,
                column=0,
                sticky="w",
                pady=3
            )

            ttk.Label(
                self.result_box,
                text=f"Rs {price:,.0f}",
                font=("Segoe UI", 11, "bold")
            ).grid(
                row=i,
                column=1,
                sticky="e",
                pady=3
            )

        self.note.config(
            text=(
                f"* = best model on the validation set "
                f"(RMSE {self.b['validation_rmse'][best]:,.0f}). "
                "Prices are in Indian rupees, as in the dataset."
            )
        )
