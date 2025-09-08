import os
import pandas as pd
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI
from langchain.agents.agent_types import AgentType
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent


def create_chatbot_agent(df):
    """
    Creates a chatbot agent that can answer questions about a pandas DataFrame.

    Args:
        df (pandas.DataFrame): The DataFrame to create the agent from.

    Returns:
        A LangChain agent that can interact with the DataFrame.
    """
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("❌ GOOGLE_API_KEY not found in environment. Check your .env file.")

    # Initialize the language model
    llm = GoogleGenerativeAI(model="gemini-pro", google_api_key=api_key)

    # Create the pandas DataFrame agent
    agent = create_pandas_dataframe_agent(
        llm,
        df,
        verbose=True,
        agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    )

    return agent

if __name__ == '__main__':
    # Load the data using our new data_loader
    from data_loader import load_data
    filepath = "data/Telco_Customer_Churn.xlsx"
    try:
        customer_data = load_data(filepath)
        # Create the agent
        chatbot = create_chatbot_agent(customer_data)
        # Example of how to use the agent
        question = "What is the total number of customers in the dataset?"
        response = chatbot.invoke(question)
        print(f"Question: {question}")
        print(f"Response: {response}")

    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")