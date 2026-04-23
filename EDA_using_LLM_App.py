import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import ollama
import os # Import os for managing paths

# Ensure ollama is running and model is pulled: ollama run gemma:2b

# Function to Perform EDA and Generate Visualizations
def eda_analysis(file_path):
    # Check if file_path is None or empty
    if not file_path:
        return "\nError: No file uploaded.", []

    df = pd.read_csv(file_path)
     
    # Fill missing values with median for numeric columns
    for col in df.select_dtypes(include=['number']).columns:
        df[col].fillna(df[col].median(), inplace=True)
   
    # Fill missing values with mode for categorical columns
    for col in df.select_dtypes(include=['object']).columns:
        df[col].fillna(df[col].mode()[0], inplace=True)
   
    # Data Summary
    summary = df.describe(include='all').to_string()
   
    # Missing Values
    missing_values = df.isnull().sum().to_string()

    # Generate AI Insights
    insights = generate_ai_insights(summary)
   
    # Generate Data Visualizations
    plot_paths = generate_visualizations(df)
   
    return f"\n Data Loaded Successfully!\n\n Summary:\n{summary}\n\n Missing Values:\n{missing_values}\n\n AI Insights:\n{insights}", plot_paths

# AI-Powered Insights using Gemma-2B (Ollama)
def generate_ai_insights(df_summary):
    try:
        prompt = f"Analyze the dataset summary and provide insights:\n\n{df_summary}"
        # Ensure 'gemma:2b' is available via ollama run gemma:2b
        response = ollama.chat(model="gemma:2b", messages=[{"role": "user", "content": prompt}])
        return response['message']['content']
    except Exception as e:
        return f"Error generating AI insights: {e}. Is Ollama running and model pulled?"

# Function to Generate Data Visualizations
def generate_visualizations(df):
    plot_paths = []
    # Define an output directory to store plots
    output_dir = "plots"
    os.makedirs(output_dir, exist_ok=True)
   
    # Histograms for Numeric Columns
    for col in df.select_dtypes(include=['number']).columns:
        plt.figure(figsize=(6,4))
        sns.histplot(df[col], bins=30, kde=True, color="blue")
        plt.title(f"Distribution of {col}")
        path = os.path.join(output_dir, f"{col}_distribution.png")
        plt.savefig(path)
        plot_paths.append(path)
        plt.close()
   
    # Correlation Heatmap (only numeric columns)
    numeric_df = df.select_dtypes(include='number') # Completed the cut-off line
    if not numeric_df.empty and len(numeric_df.columns) > 1:
        plt.figure(figsize=(8,5))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
        plt.title("Correlation Heatmap")
        path = os.path.join(output_dir, "correlation_heatmap.png")
        plt.savefig(path)
        plot_paths.append(path)
        plt.close()
        
    return plot_paths

# --- Gradio Interface ---

# Define the interface components
file_input = gr.File(label="Upload a CSV file")
output_text = gr.Textbox(label="EDA Results and AI Insights", lines=20)
# Gradio Gallery is suitable for displaying multiple images
output_gallery = gr.Gallery(label="Visualizations", columns=2)

# Create the Gradio interface
demo = gr.Interface(
    fn=eda_analysis,
    inputs=file_input,
    outputs=[output_text, output_gallery],
    title="AI-Powered EDA Platform",
    description="Upload a CSV file to perform automated EDA and generate AI-driven insights and visualizations."
)

# Launch the app
if __name__ == "__main__":
    # Note: To run this successfully, ensure Ollama is installed and running, 
    # and you have pulled the necessary model (e.g., via `ollama pull gemma:2b`)
    demo.launch()