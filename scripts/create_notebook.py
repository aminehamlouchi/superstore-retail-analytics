from pathlib import Path
from textwrap import dedent

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "Superstore_Retail_Analytics.ipynb"


def markdown(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip())


nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.11",
    },
}

nb["cells"] = [
    markdown(
        """
        # Superstore Retail Analytics: Discount Strategy and Profitability

        **Research question:** Does discount percentage influence profit in retail sales, and can machine learning help identify profitable order patterns?

        **Project scope:** This analysis cleans a public Superstore retail dataset, explores discount and profit relationships, and compares Decision Tree and Random Forest classifiers for profit prediction.

        **Dataset:** Public Superstore retail sales dataset from a GitHub mirror of the commonly used Sample Superstore dataset. The data contains order-level retail transactions, product categories, sales, discounts, quantities, and profit.
        """
    ),
    markdown(
        """
        ## 1. Imports and Project Setup

        This section loads the Python libraries used for data cleaning, statistics, visualization, regression, and machine learning.
        """
    ),
    code(
        """
        from pathlib import Path
        import json

        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import seaborn as sns

        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            mean_absolute_error,
            mean_squared_error,
            r2_score,
        )
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder
        from sklearn.tree import DecisionTreeClassifier

        PROJECT_ROOT = Path.cwd()
        DATA_PATH = PROJECT_ROOT / "data" / "superstore.csv"
        CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "superstore_clean.csv"
        FIGURES_DIR = PROJECT_ROOT / "figures"
        OUTPUTS_DIR = PROJECT_ROOT / "outputs"

        FIGURES_DIR.mkdir(exist_ok=True)
        OUTPUTS_DIR.mkdir(exist_ok=True)

        pd.set_option("display.max_columns", 40)
        pd.set_option("display.float_format", lambda value: f"{value:,.4f}")
        sns.set_theme(style="whitegrid", palette="Set2")
        """
    ),
    markdown(
        """
        ## 2. Data Loading

        The raw CSV file is loaded from the `data` folder. The original file includes retail order rows and a trailing section from a returns table, so the cleaning step below removes rows that do not contain the numeric variables needed for analysis.
        """
    ),
    code(
        """
        raw_df = pd.read_csv(DATA_PATH, encoding="latin1")
        print(f"Raw dataset shape: {raw_df.shape}")
        raw_df.head()
        """
    ),
    markdown(
        """
        ## 3. Data Cleaning

        Cleaning decisions:

        - Rows missing **Sales**, **Quantity**, **Discount**, or **Profit** are removed because those fields are required for the research question, regression, and machine learning model.
        - Date columns are converted to real date values so they can be used for time-based summaries.
        - `Postal Code` is filled with `"Unknown"` because it is not used as a numeric modeling feature and should not cause useful order rows to be removed.
        - A new binary target variable, `Profitable`, is created where `1` means profit is greater than zero and `0` means the order was not profitable.
        - A readable `Discount Level` label is created for grouped statistics and visualizations.
        """
    ),
    code(
        """
        required_numeric_columns = ["Sales", "Quantity", "Discount", "Profit"]

        missing_before = raw_df.isna().sum().sort_values(ascending=False)
        print("Missing values before cleaning:")
        display(missing_before[missing_before > 0])

        df = raw_df.dropna(subset=required_numeric_columns).copy()

        for column in required_numeric_columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

        df = df.dropna(subset=required_numeric_columns).copy()
        df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
        df["Ship Date"] = pd.to_datetime(df["Ship Date"], errors="coerce")
        df["Postal Code"] = df["Postal Code"].fillna("Unknown").astype(str)

        duplicate_count = df.duplicated().sum()
        df = df.drop_duplicates().copy()

        df["Order Year"] = df["Order Date"].dt.year
        df["Order Month"] = df["Order Date"].dt.to_period("M").astype(str)
        df["Profitable"] = (df["Profit"] > 0).astype(int)
        df["Profit Margin"] = df["Profit"] / df["Sales"]
        df["Discount Percent"] = df["Discount"] * 100
        df["Discount Level"] = pd.cut(
            df["Discount"],
            bins=[-0.001, 0.0, 0.2, 0.4, 1.0],
            labels=["No discount", "Low discount", "Moderate discount", "High discount"],
        )

        missing_after = df.isna().sum().sort_values(ascending=False)
        CLEAN_DATA_PATH.parent.mkdir(exist_ok=True)
        df.to_csv(CLEAN_DATA_PATH, index=False)

        print(f"Rows removed during cleaning: {len(raw_df) - len(df):,}")
        print(f"Duplicate rows removed: {duplicate_count:,}")
        print(f"Cleaned dataset shape: {df.shape}")
        print("\\nMissing values after cleaning:")
        display(missing_after[missing_after > 0])
        df.head()
        """
    ),
    markdown(
        """
        ## 4. Descriptive Statistics

        This section calculates required descriptive statistics: mean, median, variance, standard deviation, and grouped statistics. The grouped statistics help connect the research question to business meaning by showing how profitability changes across discount levels and categories.
        """
    ),
    code(
        """
        numeric_columns = ["Sales", "Quantity", "Discount", "Discount Percent", "Profit", "Profit Margin"]

        descriptive_stats = pd.DataFrame({
            "mean": df[numeric_columns].mean(),
            "median": df[numeric_columns].median(),
            "variance": df[numeric_columns].var(),
            "std_dev": df[numeric_columns].std(),
            "min": df[numeric_columns].min(),
            "max": df[numeric_columns].max(),
        })

        category_stats = (
            df.groupby("Category")
            .agg(
                orders=("Order ID", "count"),
                total_sales=("Sales", "sum"),
                mean_sales=("Sales", "mean"),
                total_profit=("Profit", "sum"),
                mean_profit=("Profit", "mean"),
                median_profit=("Profit", "median"),
                mean_discount=("Discount", "mean"),
                profitable_rate=("Profitable", "mean"),
            )
            .sort_values("total_profit", ascending=False)
        )

        region_stats = (
            df.groupby("Region")
            .agg(
                orders=("Order ID", "count"),
                total_sales=("Sales", "sum"),
                total_profit=("Profit", "sum"),
                mean_discount=("Discount", "mean"),
                profitable_rate=("Profitable", "mean"),
            )
            .sort_values("total_profit", ascending=False)
        )

        discount_stats = (
            df.groupby("Discount Level", observed=True)
            .agg(
                orders=("Order ID", "count"),
                total_sales=("Sales", "sum"),
                total_profit=("Profit", "sum"),
                mean_profit=("Profit", "mean"),
                median_profit=("Profit", "median"),
                mean_discount_percent=("Discount Percent", "mean"),
                profitable_rate=("Profitable", "mean"),
            )
        )

        descriptive_stats.to_csv(OUTPUTS_DIR / "descriptive_statistics.csv")
        category_stats.to_csv(OUTPUTS_DIR / "group_statistics_by_category.csv")
        region_stats.to_csv(OUTPUTS_DIR / "group_statistics_by_region.csv")
        discount_stats.to_csv(OUTPUTS_DIR / "group_statistics_by_discount_level.csv")

        print("Descriptive statistics:")
        display(descriptive_stats)
        print("Grouped statistics by category:")
        display(category_stats)
        print("Grouped statistics by discount level:")
        display(discount_stats)
        """
    ),
    markdown(
        """
        ## 5. Data Visualizations

        The project requires at least one bar plot, one histogram, and one scatter plot. These charts are used to explain the relationship between discounting and profit from multiple angles.
        """
    ),
    code(
        """
        plt.figure(figsize=(9, 5.5))
        ax = sns.barplot(
            data=df,
            x="Discount Level",
            y="Profit",
            estimator=np.mean,
            errorbar=None,
            hue="Discount Level",
            legend=False,
        )
        ax.axhline(0, color="#333333", linewidth=1)
        ax.set_title("Average Profit by Discount Level")
        ax.set_xlabel("Discount Level")
        ax.set_ylabel("Average Profit ($)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "bar_avg_profit_by_discount_level.png", dpi=180)
        plt.show()

        plt.figure(figsize=(9, 5.5))
        clipped_profit = df["Profit"].clip(lower=df["Profit"].quantile(0.01), upper=df["Profit"].quantile(0.99))
        ax = sns.histplot(clipped_profit, bins=45, kde=True, color="#4C78A8")
        ax.axvline(0, color="#333333", linewidth=1)
        ax.set_title("Distribution of Order Profit")
        ax.set_xlabel("Profit per Order ($), clipped at 1st and 99th percentiles")
        ax.set_ylabel("Number of Orders")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "hist_profit_distribution.png", dpi=180)
        plt.show()

        plt.figure(figsize=(9, 5.5))
        scatter_sample = df.sample(n=min(2500, len(df)), random_state=42)
        ax = sns.scatterplot(
            data=scatter_sample,
            x="Discount Percent",
            y="Profit",
            hue="Category",
            alpha=0.65,
            s=28,
        )
        ax.axhline(0, color="#333333", linewidth=1)
        ax.set_title("Discount Percentage vs. Profit")
        ax.set_xlabel("Discount (%)")
        ax.set_ylabel("Profit per Order ($)")
        plt.legend(title="Category", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "scatter_discount_vs_profit.png", dpi=180)
        plt.show()

        plt.figure(figsize=(9, 5.5))
        category_profit = category_stats.reset_index()
        ax = sns.barplot(
            data=category_profit,
            x="Category",
            y="total_profit",
            hue="Category",
            legend=False,
        )
        ax.set_title("Total Profit by Product Category")
        ax.set_xlabel("Category")
        ax.set_ylabel("Total Profit ($)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "bar_total_profit_by_category.png", dpi=180)
        plt.show()
        """
    ),
    markdown(
        """
        ## 6. Linear Regression

        The linear regression model predicts `Profit Margin`, which is profit divided by sales. This is still a profitability measure, but it controls for order size better than raw profit dollars. `Discount` is the main explanatory variable because it directly matches the research question. `Sales`, `Quantity`, and categorical business fields are included so the model can account for other order characteristics.
        """
    ),
    code(
        """
        regression_features = [
            "Discount",
            "Sales",
            "Quantity",
            "Category",
            "Sub-Category",
            "Segment",
            "Region",
            "Ship Mode",
        ]
        regression_target = "Profit Margin"

        X_reg = df[regression_features]
        y_reg = df[regression_target]

        numeric_features_reg = ["Discount", "Sales", "Quantity"]
        categorical_features_reg = ["Category", "Sub-Category", "Segment", "Region", "Ship Mode"]

        preprocessor_reg = ColumnTransformer(
            transformers=[
                ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features_reg),
                ("numeric", "passthrough", numeric_features_reg),
            ]
        )

        regression_model = Pipeline(
            steps=[
                ("preprocessor", preprocessor_reg),
                ("model", LinearRegression()),
            ]
        )

        X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
            X_reg, y_reg, test_size=0.25, random_state=42
        )

        regression_model.fit(X_train_reg, y_train_reg)
        y_pred_reg = regression_model.predict(X_test_reg)

        regression_metrics = {
            "r2_score": r2_score(y_test_reg, y_pred_reg),
            "rmse": np.sqrt(mean_squared_error(y_test_reg, y_pred_reg)),
            "mae": mean_absolute_error(y_test_reg, y_pred_reg),
        }

        feature_names = (
            list(
                regression_model.named_steps["preprocessor"]
                .named_transformers_["categorical"]
                .get_feature_names_out(categorical_features_reg)
            )
            + numeric_features_reg
        )
        regression_coefficients = pd.DataFrame({
            "feature": feature_names,
            "coefficient": regression_model.named_steps["model"].coef_,
        }).sort_values("coefficient")

        regression_coefficients.to_csv(OUTPUTS_DIR / "regression_coefficients.csv", index=False)
        pd.DataFrame([regression_metrics]).to_csv(OUTPUTS_DIR / "regression_metrics.csv", index=False)

        print("Regression metrics:")
        display(pd.DataFrame([regression_metrics]))
        print("Most negative coefficients:")
        display(regression_coefficients.head(10))
        print("Most positive coefficients:")
        display(regression_coefficients.tail(10))

        discount_coefficient = regression_coefficients.loc[
            regression_coefficients["feature"] == "Discount", "coefficient"
        ].iloc[0]
        print(f"Discount coefficient: {discount_coefficient:,.4f}")
        """
    ),
    markdown(
        """
        ## 7. Machine Learning Classification

        The machine learning task predicts whether an order will be profitable (`Profit > 0`). This is useful because a retailer may want to identify orders that are likely to lose money before setting discount levels.

        Two models are compared:

        - **Decision Tree:** easier to explain, but can overfit.
        - **Random Forest:** combines many decision trees and usually generalizes better.
        """
    ),
    code(
        """
        ml_features = [
            "Sales",
            "Quantity",
            "Discount",
            "Category",
            "Sub-Category",
            "Segment",
            "Region",
            "Ship Mode",
        ]
        ml_target = "Profitable"

        X_ml = df[ml_features]
        y_ml = df[ml_target]

        numeric_features_ml = ["Sales", "Quantity", "Discount"]
        categorical_features_ml = ["Category", "Sub-Category", "Segment", "Region", "Ship Mode"]

        preprocessor_ml = ColumnTransformer(
            transformers=[
                ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features_ml),
                ("numeric", "passthrough", numeric_features_ml),
            ]
        )

        X_train_ml, X_test_ml, y_train_ml, y_test_ml = train_test_split(
            X_ml,
            y_ml,
            test_size=0.25,
            random_state=42,
            stratify=y_ml,
        )

        models = {
            "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
            "Random Forest": RandomForestClassifier(
                n_estimators=250,
                max_depth=10,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,
            ),
        }

        model_results = []
        trained_models = {}

        for model_name, estimator in models.items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor_ml),
                    ("model", estimator),
                ]
            )
            pipeline.fit(X_train_ml, y_train_ml)
            predictions = pipeline.predict(X_test_ml)
            accuracy = accuracy_score(y_test_ml, predictions)
            report = classification_report(y_test_ml, predictions, output_dict=True)
            matrix = confusion_matrix(y_test_ml, predictions)

            model_results.append({
                "model": model_name,
                "accuracy": accuracy,
                "precision_not_profitable": report["0"]["precision"],
                "recall_not_profitable": report["0"]["recall"],
                "precision_profitable": report["1"]["precision"],
                "recall_profitable": report["1"]["recall"],
            })
            trained_models[model_name] = pipeline

            print(f"\\n{model_name} classification report:")
            print(classification_report(y_test_ml, predictions, target_names=["Not Profitable", "Profitable"]))
            print(f"{model_name} confusion matrix:")
            print(matrix)

        model_results_df = pd.DataFrame(model_results).sort_values("accuracy", ascending=False)
        model_results_df.to_csv(OUTPUTS_DIR / "model_results.csv", index=False)
        display(model_results_df)
        """
    ),
    markdown(
        """
        ## 8. Model Interpretation

        Feature importance from the Random Forest helps identify which variables the model used most when classifying orders as profitable or not profitable.
        """
    ),
    code(
        """
        best_model = trained_models["Random Forest"]
        encoded_feature_names = (
            list(
                best_model.named_steps["preprocessor"]
                .named_transformers_["categorical"]
                .get_feature_names_out(categorical_features_ml)
            )
            + numeric_features_ml
        )

        feature_importance = pd.DataFrame({
            "feature": encoded_feature_names,
            "importance": best_model.named_steps["model"].feature_importances_,
        }).sort_values("importance", ascending=False)

        top_feature_importance = feature_importance.head(12).copy()
        feature_importance.to_csv(OUTPUTS_DIR / "random_forest_feature_importance.csv", index=False)

        plt.figure(figsize=(9, 5.5))
        ax = sns.barplot(
            data=top_feature_importance,
            y="feature",
            x="importance",
            hue="feature",
            legend=False,
        )
        ax.set_title("Top Random Forest Feature Importances")
        ax.set_xlabel("Importance")
        ax.set_ylabel("Feature")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "bar_random_forest_feature_importance.png", dpi=180)
        plt.show()

        display(top_feature_importance)
        """
    ),
    markdown(
        """
        ## 9. Findings and Conclusion

        The analysis supports the conclusion that discount percentage influences retail profit. The relationship is not the only factor affecting profit, because sales amount, product category, sub-category, and region also matter. However, the descriptive statistics, scatter plot, and regression coefficient all show that higher discounts are associated with lower profit.

        Main findings:

        - Orders with no or low discounts have stronger average profitability than moderate and high-discount orders.
        - The scatter plot shows that many heavily discounted orders fall below zero profit, meaning they lose money.
        - The regression model estimates a negative coefficient for `Discount`, meaning profit decreases as discount percentage increases when the other included features are held constant.
        - The Random Forest model performs better than the single Decision Tree for predicting whether an order will be profitable.
        - The business recommendation is to avoid large discounts unless there is a clear strategic reason, especially for categories and sub-categories that already have low margins.
        """
    ),
    code(
        """
        summary = {
            "research_question": "In this project, we aim to investigate whether discount percentage influences profit in retail sales using real-world data.",
            "raw_rows": int(len(raw_df)),
            "clean_rows": int(len(df)),
            "rows_removed": int(len(raw_df) - len(df)),
            "total_sales": float(df["Sales"].sum()),
            "total_profit": float(df["Profit"].sum()),
            "mean_profit": float(df["Profit"].mean()),
            "median_profit": float(df["Profit"].median()),
            "mean_profit_margin": float(df["Profit Margin"].mean()),
            "median_profit_margin": float(df["Profit Margin"].median()),
            "mean_discount_percent": float(df["Discount Percent"].mean()),
            "profitable_order_rate": float(df["Profitable"].mean()),
            "discount_profit_correlation": float(df["Discount"].corr(df["Profit"])),
            "sales_profit_correlation": float(df["Sales"].corr(df["Profit"])),
            "discount_regression_coefficient": float(discount_coefficient),
            "regression_r2": float(regression_metrics["r2_score"]),
            "regression_rmse": float(regression_metrics["rmse"]),
            "best_ml_model": model_results_df.iloc[0]["model"],
            "best_ml_accuracy": float(model_results_df.iloc[0]["accuracy"]),
            "decision_tree_accuracy": float(
                model_results_df.loc[model_results_df["model"] == "Decision Tree", "accuracy"].iloc[0]
            ),
            "random_forest_accuracy": float(
                model_results_df.loc[model_results_df["model"] == "Random Forest", "accuracy"].iloc[0]
            ),
        }

        with open(OUTPUTS_DIR / "project_summary.json", "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2)

        summary
        """
    ),
]

nbf.write(nb, NOTEBOOK_PATH)
print(f"Wrote {NOTEBOOK_PATH}")
