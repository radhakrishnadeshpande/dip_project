# import pandas as pd
# import plotly.express as px

# # Load CSV
# df = pd.read_csv("/Users/radhakrishnadeshpande/Downloads/dip_assignments/dip_project/outputs/experiment_results/experiment_results.csv")

# # convert alpha for grouping
# df["alpha"] = df["alpha"].astype(str)

# # keep correct BG order
# order = ["median", "gaussian", "morph_open"]
# df["bg_method"] = pd.Categorical(df["bg_method"], order)

# # group and average over all images
# df_group = (
#     df.groupby(["bg_method", "alpha"])["avg_score"]
#       .mean()
#       .reset_index()
# )

# # plot grouped bar chart
# fig = px.bar(
#     df_group,
#     x="bg_method",
#     y="avg_score",
#     color="alpha",
#     barmode="group",
#     text="avg_score",
#     title="Ablation Study (Mean Avg Score Across Images)",
# )

# fig.update_layout(
#     template="plotly_white",
#     xaxis_title="Background Method",
#     yaxis_title="Mean Avg Score",
#     legend_title="α",
#     font=dict(size=14),
# )

# fig.update_traces(texttemplate='%{text:.2f}', textposition='outside')

# fig.show()
import pandas as pd
import plotly.express as px

# Load CSV
df = pd.read_csv("/Users/radhakrishnadeshpande/Downloads/dip_assignments/dip_project/outputs/experiment_results/experiment_results.csv")

# convert alpha for grouping
df["alpha"] = df["alpha"].astype(str)

# keep correct BG order
order = ["median", "gaussian", "morph_open"]
df["bg_method"] = pd.Categorical(df["bg_method"], order)

# group and average best score over all images
df_group = (
    df.groupby(["bg_method", "alpha"])["best_score"]
      .mean()
      .reset_index()
)

# plot grouped bar chart
fig = px.bar(
    df_group,
    x="bg_method",
    y="best_score",
    color="alpha",
    barmode="group",
    text="best_score",
    title="Ablation Study (Mean Best Score Across Images)",
)

fig.update_layout(
    template="plotly_white",
    xaxis_title="Background Method",
    yaxis_title="Mean Best Score",
    legend_title="α",
    font=dict(size=14),
)

fig.update_traces(texttemplate='%{text:.2f}', textposition='outside')

fig.show()
