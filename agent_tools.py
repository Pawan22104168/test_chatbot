import pandas as pd
import plotly.express as px

df = pd.read_excel(r"C:\Users\admin\Desktop\FileBot\data\Telco_Cusomer_Churn.xlsx")  # Update path if needed
def python_code_executor(code: str):
    local_vars = {"df": df, "px": px}
    exec(code, {}, local_vars)
    fig = local_vars.get("fig", None)
    if fig:
        return fig.to_html()
    return "Python code executed successfully. No graph generated."
import os 
print(os.getcwd())