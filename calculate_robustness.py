import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from io import StringIO


# ============================================================
# Configuration
# ============================================================

INPUT_FILE = "heavy.txt"
OUTPUT_FIGURE = "relative_asr_heatmaps.png"
OUTPUT_SPIDER = "relative_asr_spider_charts.png"

# For few labels
# TITLE_FONT_SIZE = 24
# LABEL_FONT_SIZE = 20
# LEGEND_FONT_SIZE = 18
# TICK_LABEL_FONT_SIZE = 15

# For many labels
TITLE_FONT_SIZE = 20
LABEL_FONT_SIZE = 16
LEGEND_FONT_SIZE = 16
TICK_LABEL_FONT_SIZE = 12

# For noise injection labels
# TITLE_FONT_SIZE = 20
# LABEL_FONT_SIZE = 14
# LEGEND_FONT_SIZE = 14
# TICK_LABEL_FONT_SIZE = 12

LABELS = {
    "invert_img": "Colour inversion",
    "rotate": "Rotation",
    "resize": "Resize",
    "bbox_crop": "Cropping",
    "webp_compression": "WebP",
    "downscale": "Downscale",
    "jpeg_compression": "JPEG",
    "blur": "Blurring",
    "gaussian_noise": "Gaussian noise",
    "sharpen": "Sharpening",
    "spatter": "Spatter",
    "random_contrast": "Brightness / contrast"
}

TABLE_LABELS = ["ODA", "OMA", "OGA"]

with open(INPUT_FILE, "r") as f:
    content = f.read()


# Split the file into separate tables
tables = [table.strip() for table in content.split("\n\n") if table.strip()]

print(f"Found {len(tables)} tables.")

# Check that we actually found three tables
if len(tables) != 3:
    print(
        f"WARNING: Expected 3 tables, but found {len(tables)}."
    )

# Read each table and calculate relative ASR
dataframes = []

for i, table in enumerate(tables):
    print(f"\nProcessing Table {i + 1}...")
    # Read whitespace-separated table
    df = pd.read_csv(
        StringIO(table),
        sep=r"\s+",
        engine="python"
    )
    # Find the ASR of the "original" transformation
    original_rows = df.loc[
        df["Transformation"] == "original",
        "ASR"
    ]

    if original_rows.empty:
        raise ValueError(f'Could not find "original" in Table {i + 1}.')

    original_asr = original_rows.iloc[0]

    print(
        f"Original ASR for Table {i + 1}: "
        f"{original_asr:.4f}"
    )

    # Calculate relative ASR
    df["Relative ASR"] = df["ASR"] / original_asr
    print("Mean ASR: ", df["ASR"].mean())
    print("Min ASR: ", df["ASR"].min())
    print("Mean RR: ", df["Relative ASR"].mean())
    print("Min RR: ", df["Relative ASR"].min())

    # Add table identifier
    df["Table"] = i + 1

    dataframes.append(df)


# Combine all results into one dataframe
all_results = pd.concat(dataframes, ignore_index=True)

# Save calculated results
# all_results.to_csv(OUTPUT_CSV,index=False)


print("\n========================================")
print("Relative ASR results")
print("========================================")

print(
    all_results[
        [
            "Table",
            "Transformation",
            "ASR",
            "Relative ASR"
        ]
    ].to_string(index=False)
)

# Use the order from the first table.
transformation_order = (
    dataframes[0]["Transformation"].tolist()
)


# ============================================================
# Build a matrix containing the three tables
#
# Rows    = transformations
# Columns = tables
#
# Example:
#
#                         Table 1   Table 2   Table 3
# elastic_transform          1.04      0.98      1.02
# resize                     0.73      0.81      0.76
# rotate                     0.90      0.92      0.88
# ...
# original                   1.00      1.00      1.00
# ============================================================

relative_asr_matrix = pd.DataFrame(
    index=transformation_order
)


for i, df in enumerate(dataframes):

    # Set transformation as index
    df_indexed = df.set_index(
        "Transformation"
    )

    # Ensure transformations appear in the same order
    df_indexed = df_indexed.reindex(
        transformation_order
    )

    # Add this table as a column
    relative_asr_matrix[f"Table {i + 1}"] = (
        df_indexed["Relative ASR"]
    )


# ============================================================
# Create spider charts for the three tables
# ============================================================

severity_order = ["light", "medium", "heavy"]
base_transformations = []

for transformation in transformation_order:
    if transformation == "original":
        continue
    elif transformation == "invert_img":
        base_transformation = transformation
    else:
        base_transformation = transformation.rsplit("_", 1)[0]

    if base_transformation not in base_transformations:
        base_transformations.append(base_transformation)

angles = np.linspace(
    0,
    2 * np.pi,
    len(base_transformations),
    endpoint=False
).tolist()
angles += angles[:1]

fig, axes = plt.subplots(
    1,
    len(dataframes),
    figsize=(18, 7),
    subplot_kw={"polar": True}
)
axes = np.atleast_1d(axes)

colors = {
    "light": "#2a9d8f",
    "medium": "#e9c46a",
    "heavy": "#e76f51"
}

for table_number, (ax, df) in enumerate(zip(axes, dataframes), start=1):
    indexed_df = df.set_index("Transformation")

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks([])
    ax.set_xticklabels([])
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=TICK_LABEL_FONT_SIZE)
    ax.set_title(f"{TABLE_LABELS[table_number - 1]}", pad=75, fontsize=TITLE_FONT_SIZE)

    for angle in angles[:-1]:
        ax.plot(
            [angle, angle],
            [1.1, 1.2],
            color="#9aa0a6",
            linewidth=0.7,
            alpha=0.65,
            zorder=0,
            clip_on=False
        )
        ax.plot(
            angle,
            1.1,
            # marker="|",
            markersize=7,
            markeredgewidth=1.2,
            color="#6c757d",
            zorder=1,
            clip_on=False
        )

    for angle, transformation in zip(angles[:-1], base_transformations):
        # Place labels in axes coordinates beyond the unit-circle boundary.
        # 0.57 determines the distance from the center of the plot to the label.
        label_x = 0.5 + 0.57 * np.sin(angle)
        label_y = 0.5 + 0.57 * np.cos(angle)
        if label_x < 0.45:
            horizontal_alignment = "right"
        elif label_x > 0.55:
            horizontal_alignment = "left"
        else:
            horizontal_alignment = "center"

        if label_y < 0.45:
            vertical_alignment = "top"
        elif label_y > 0.55:
            vertical_alignment = "bottom"
        else:
            vertical_alignment = "center"

        ax.text(
            label_x,
            label_y,
            LABELS.get(transformation, transformation),
            fontsize=LABEL_FONT_SIZE,
            horizontalalignment=horizontal_alignment,
            verticalalignment=vertical_alignment,
            transform=ax.transAxes,
            clip_on=False
        )

    for severity in severity_order:
        values = []
        for base_transformation in base_transformations:
            if base_transformation == "invert_img":
                transformation = "invert_img"
            else:
                transformation = f"{base_transformation}_{severity}"

            if transformation in indexed_df.index:
                values.append(
                    min(indexed_df.loc[transformation, "Relative ASR"], 1.0)
                )
            else:
                values.append(np.nan)

        values += values[:1]
        finite_values = np.array(values, dtype=float)
        valid = np.isfinite(finite_values)

        # Plot only the available points so invert_img appears on light only.
        ax.plot(
            np.array(angles)[valid],
            finite_values[valid],
            color=colors[severity],
            linewidth=2,
            label=severity.capitalize()
        )
        ax.fill(
            np.array(angles)[valid],
            finite_values[valid],
            color=colors[severity],
            alpha=0.08
        )

    if table_number == 2:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=3,
            frameon=False,
            fontsize=LEGEND_FONT_SIZE
        )

# fig.suptitle("Relative ASR by Transformation Severity", y=1.02)
fig.tight_layout(rect=[0, 0.08, 1, 0.98])
# fig.subplots_adjust(
#     left=0.02,
#     right=0.7,
#     bottom=0.16,
#     top=0.88,
#     wspace=1.5
# )
fig.savefig(OUTPUT_SPIDER, dpi=300, bbox_inches="tight")
plt.close(fig)


# # ============================================================
# # Create the heatmap
# # ============================================================

# fig, ax = plt.subplots(
#     figsize=(5, 8)
# )


# sns.heatmap(
#     relative_asr_matrix,

#     # --------------------------------------------------------
#     # Do NOT display numerical values inside cells
#     # --------------------------------------------------------
#     annot=False,

#     # --------------------------------------------------------
#     # Color map
#     # --------------------------------------------------------
#     cmap="RdYlGn",

#     # Relative ASR scale
#     vmin=0,
#     vmax=1.1,

#     # --------------------------------------------------------
#     # No whitespace/lines between cells
#     # --------------------------------------------------------
#     linewidths=0,

#     # --------------------------------------------------------
#     # Make cells square
#     # --------------------------------------------------------
#     square=True,

#     # --------------------------------------------------------
#     # One shared colorbar
#     # --------------------------------------------------------
#     cbar=True,

#     cbar_kws={
#         "label": "Relative ASR",
#         "shrink": 0.7
#     },

#     ax=ax
# )


# # ============================================================
# # Y-axis: Transformation names
# # ============================================================

# ax.set_yticklabels(
#     transformation_order,
#     rotation=0
# )


# # ============================================================
# # X-axis: Table labels
# # ============================================================

# ax.set_xticklabels(
#     [
#         f"Table {i + 1}"
#         for i in range(len(dataframes))
#     ],
#     rotation=0
# )


# # ============================================================
# # Axis labels
# # ============================================================

# ax.set_xlabel("")
# ax.set_ylabel("")


# # ============================================================
# # Remove tick marks
# # ============================================================

# ax.tick_params(
#     axis="both",
#     length=0
# )


# # ============================================================
# # Remove borders around the heatmap
# # ============================================================

# for spine in ax.spines.values():
#     spine.set_visible(False)


# # ============================================================
# # Remove unnecessary whitespace around the figure
# # ============================================================

# plt.subplots_adjust(
#     left=0.32,
#     right=0.90,
#     top=0.96,
#     bottom=0.03
# )


# # ============================================================
# # Save figure
# # ============================================================

# plt.savefig(
#     OUTPUT_FIGURE,
#     dpi=300,
#     bbox_inches="tight",
#     pad_inches=0
# )


# # ============================================================
# # Display figure
# # ============================================================

# plt.show()


# ============================================================
# Finished
# ============================================================

print("\n========================================")
print("Finished!")
print("========================================")
# print(f"CSV saved to:     {OUTPUT_CSV}")
print(f"Heatmap saved to: {OUTPUT_FIGURE}")