from pathlib import Path
import json

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "Superstore_Retail_Analytics_Report.docx"
FIGURES_DIR = ROOT / "figures"
OUTPUTS_DIR = ROOT / "outputs"


def money(value):
    return f"${value:,.2f}"


def pct(value):
    return f"{value * 100:.2f}%"


def set_cell_text(cell, text, bold=False):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    run = paragraph.add_run(str(text))
    run.bold = bold
    for paragraph in cell.paragraphs:
        for run in paragraph.runs:
            run.font.size = Pt(9)


def add_table(document, headers, rows):
    table = document.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for idx, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[idx], header, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            set_cell_text(cells[idx], value)
    return table


def add_figure_cell(cell, image_path, caption):
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Inches(3.0))
    caption_p = cell.add_paragraph(caption)
    caption_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in caption_p.runs:
        run.font.size = Pt(8)
        run.font.italic = True


def add_heading(document, text, level=1):
    paragraph = document.add_heading(text, level=level)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return paragraph


with open(OUTPUTS_DIR / "project_summary.json", encoding="utf-8") as file:
    summary = json.load(file)

category_stats = pd.read_csv(OUTPUTS_DIR / "group_statistics_by_category.csv")
discount_stats = pd.read_csv(OUTPUTS_DIR / "group_statistics_by_discount_level.csv")
model_results = pd.read_csv(OUTPUTS_DIR / "model_results.csv")
regression_metrics = pd.read_csv(OUTPUTS_DIR / "regression_metrics.csv").iloc[0].to_dict()

REPORT_PATH.parent.mkdir(exist_ok=True)
document = Document()

section = document.sections[0]
section.top_margin = Inches(0.65)
section.bottom_margin = Inches(0.65)
section.left_margin = Inches(0.7)
section.right_margin = Inches(0.7)

styles = document.styles
styles["Normal"].font.name = "Aptos"
styles["Normal"].font.size = Pt(10.5)
styles["Title"].font.name = "Aptos Display"
styles["Title"].font.size = Pt(18)
styles["Heading 1"].font.name = "Aptos Display"
styles["Heading 1"].font.size = Pt(13)
styles["Heading 2"].font.name = "Aptos Display"
styles["Heading 2"].font.size = Pt(11.5)

title = document.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
title_run = title.add_run("Discount Strategy and Profitability in Superstore Retail Sales")
title_run.bold = True
title_run.font.size = Pt(18)
title_run.font.color.rgb = RGBColor(28, 57, 91)

subtitle = document.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
subtitle.add_run("Portfolio analytics project | Amine Hamlouchi").italic = True

rq = document.add_paragraph()
rq.alignment = WD_ALIGN_PARAGRAPH.CENTER
rq_run = rq.add_run(summary["research_question"])
rq_run.bold = True
rq_run.font.size = Pt(11.5)

add_heading(document, "Problem Statement")
document.add_paragraph(
    "Retailers often use discounts to increase demand, but larger discounts can also reduce margins and turn otherwise successful orders into losses. "
    "This project studies whether discount percentage influences profitability in real-world retail transactions. The analysis combines descriptive statistics, visualizations, linear regression, and two machine learning models."
)

add_heading(document, "Dataset Description and Cleaning")
document.add_paragraph(
    "The dataset is a public Superstore retail sales CSV containing order-level records with order dates, customer segments, regions, categories, sub-categories, sales, quantity, discount, and profit. "
    "The raw file contained 10,800 rows, but the final section of the file included incomplete return-table rows rather than full sales transactions. Rows missing Sales, Quantity, Discount, or Profit were removed because those fields are required for the research question and all models."
)
document.add_paragraph(
    f"After cleaning, the dataset contained {summary['clean_rows']:,} usable order rows. "
    "Postal Code was filled with Unknown because it was not used as a numeric modeling feature. Date columns were converted to date values, and two derived fields were created: Profit Margin, defined as Profit divided by Sales, and Profitable, defined as 1 when Profit is greater than zero."
)

cleaning_rows = [
    ["Raw rows", f"{summary['raw_rows']:,}"],
    ["Cleaned rows", f"{summary['clean_rows']:,}"],
    ["Rows removed", f"{summary['rows_removed']:,}"],
    ["Total sales", money(summary["total_sales"])],
    ["Total profit", money(summary["total_profit"])],
    ["Average discount", f"{summary['mean_discount_percent']:.2f}%"],
    ["Profitable order rate", pct(summary["profitable_order_rate"])],
]
add_table(document, ["Cleaning / Dataset Measure", "Value"], cleaning_rows)

add_heading(document, "Descriptive Statistics and Visualizations")
document.add_paragraph(
    f"The cleaned data shows average order profit of {money(summary['mean_profit'])}, median order profit of {money(summary['median_profit'])}, and an average discount of {summary['mean_discount_percent']:.2f}%. "
    f"The correlation between Discount and Profit is {summary['discount_profit_correlation']:.3f}, which indicates a negative relationship. This does not prove causation by itself, but it is consistent with the pattern seen in the charts and regression model."
)

discount_rows = []
for _, row in discount_stats.iterrows():
    discount_rows.append([
        row["Discount Level"],
        f"{int(row['orders']):,}",
        money(row["mean_profit"]),
        money(row["total_profit"]),
        pct(row["profitable_rate"]),
    ])
add_table(
    document,
    ["Discount Level", "Orders", "Mean Profit", "Total Profit", "Profitable Rate"],
    discount_rows,
)

visual_table = document.add_table(rows=2, cols=2)
visual_table.alignment = WD_TABLE_ALIGNMENT.CENTER
add_figure_cell(
    visual_table.rows[0].cells[0],
    FIGURES_DIR / "bar_avg_profit_by_discount_level.png",
    "Bar plot: average profit by discount level",
)
add_figure_cell(
    visual_table.rows[0].cells[1],
    FIGURES_DIR / "hist_profit_distribution.png",
    "Histogram: distribution of order profit",
)
add_figure_cell(
    visual_table.rows[1].cells[0],
    FIGURES_DIR / "scatter_discount_vs_profit.png",
    "Scatter plot: discount percentage vs. profit",
)
add_figure_cell(
    visual_table.rows[1].cells[1],
    FIGURES_DIR / "bar_total_profit_by_category.png",
    "Category context: total profit by category",
)

document.add_section(WD_SECTION.NEW_PAGE)

add_heading(document, "Linear Regression Results")
document.add_paragraph(
    "The regression model predicts Profit Margin instead of raw profit dollars because margin controls for order size. This makes the model more directly tied to discount strategy: two orders can have very different sales totals, but profit margin shows how much profit is retained relative to revenue."
)
document.add_paragraph(
    f"The explanatory features were Discount, Sales, Quantity, Category, Sub-Category, Segment, Region, and Ship Mode. The model achieved an R-squared value of {regression_metrics['r2_score']:.3f}, RMSE of {regression_metrics['rmse']:.3f}, and MAE of {regression_metrics['mae']:.3f}. "
    f"The coefficient for Discount was {summary['discount_regression_coefficient']:.3f}. Because Discount is stored from 0 to 1, this means a 10 percentage point increase in discount is associated with about a {abs(summary['discount_regression_coefficient']) * 0.10:.3f} decrease in predicted profit margin, holding the other included features constant."
)
document.add_paragraph(
    "The regression result supports the research question: higher discount levels are linked to lower profitability. The model should not be interpreted as perfect causal proof, but it provides strong evidence that discount percentage is a major profitability signal in this dataset."
)

add_heading(document, "Machine Learning Results")
document.add_paragraph(
    "The machine learning task predicts whether an order is profitable. The target variable is Profitable, where 1 means Profit is greater than zero and 0 means the order lost money or broke even. The project compares a Decision Tree and a Random Forest to evaluate performance tradeoffs."
)

ml_rows = []
for _, row in model_results.iterrows():
    ml_rows.append([
        row["model"],
        pct(row["accuracy"]),
        pct(row["precision_not_profitable"]),
        pct(row["recall_not_profitable"]),
        pct(row["precision_profitable"]),
        pct(row["recall_profitable"]),
    ])
add_table(
    document,
    ["Model", "Accuracy", "Precision: Not Profitable", "Recall: Not Profitable", "Precision: Profitable", "Recall: Profitable"],
    ml_rows,
)

document.add_paragraph(
    f"The Decision Tree had the highest overall accuracy at {pct(summary['decision_tree_accuracy'])}. "
    f"The Random Forest was slightly lower in overall accuracy at {pct(summary['random_forest_accuracy'])}, but it identified not-profitable orders more aggressively, with higher recall for the not-profitable class. "
    "That distinction matters because a retailer may care more about catching likely loss-making orders than maximizing overall accuracy."
)

paragraph = document.add_paragraph()
paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = paragraph.add_run()
run.add_picture(str(FIGURES_DIR / "bar_random_forest_feature_importance.png"), width=Inches(5.8))
caption = document.add_paragraph("Random Forest feature importance shows which inputs were most useful for predicting whether an order would be profitable.")
caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
for run in caption.runs:
    run.font.size = Pt(8)
    run.font.italic = True

add_heading(document, "Conclusion")
document.add_paragraph(
    "The project findings show that discount percentage does influence profitability in the Superstore data. Orders with no discount and low discount levels are much more profitable on average, while moderate and high discounts produce negative average profit. The regression model confirms this relationship through a negative discount coefficient, and the machine learning models show that discount can help classify whether an order is likely to be profitable."
)
document.add_paragraph(
    "A practical recommendation is that the retailer should avoid large discounts unless there is a clear reason, such as clearing inventory or supporting a customer-retention strategy. Discount policies should be reviewed by category and sub-category because the effect is not identical across product types. In general, the data suggests that heavy discounting creates a real risk of losing money even when it increases sales volume."
)
document.add_paragraph(
    "Dataset source: https://raw.githubusercontent.com/leonism/sample-superstore/master/data/superstore.csv"
)

document.save(REPORT_PATH)
print(f"Wrote {REPORT_PATH}")
