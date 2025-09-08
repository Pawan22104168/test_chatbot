import json
from langchain.prompts import PromptTemplate

template = PromptTemplate(
    template="""
You are a helpful data assistant. Respond ONLY in JSON format:

For plain answers:
{{
  "type": "text",
  "content": "<your answer here>"
}}

For graphs or data visualization, respond with Python code that uses the dataset variable named 'df' to create a plot in a variable named 'fig':
{{
  "type": "graph",
  "content": "<python code here>"
}}

Question: {query}
""",
    input_variables=["query"],
    validate_template=True
)

# Save template as JSON for reuse
with open("prompt_template.json", "w") as f:
    json.dump(template.dict(), f, indent=2)
