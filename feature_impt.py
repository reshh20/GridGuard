import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Simulated feature importances from your project
features = ['Rain_Impact', 'Pressure_Deviation', 'Load_per_Voltage', 'Wind_Pressure_Interaction']
importances = [0.35, 0.30, 0.25, 0.10]

# Create DataFrame
fi_df = pd.DataFrame({'Feature': features, 'Importance': importances})
fi_df = fi_df.sort_values(by='Importance', ascending=True)

# Plot
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=fi_df, palette='coolwarm')
plt.title('Feature Importance for Grid Fault Prediction', fontsize=14)
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.tight_layout()

# Save plot as image
plt.savefig("feature_importance_plot.png")
plt.show()
