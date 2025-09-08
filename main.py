import os
import json
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.agents import initialize_agent, AgentType, Tool
from vectorstore import load_vectorstore
from agent_tools import python_code_executor
from agent_parser import CustomAgentOutputParser
from langchain.prompts import PromptTemplate


def load_prompt_template(path="prompt_template.json"):
    with open(path, "r") as f:
        data = json.load(f)
    return PromptTemplate(**data)


def main():
    # Load environment variables
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("❌ GOOGLE_API_KEY not found in environment. Check your .env file.")

    # Load vectorstore
    vectorstore = load_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Use Gemini (correct model)
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",  # ✅ fixed model
        google_api_key=api_key,
        temperature=0.0
    )

    # Retrieval QA
    qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever)

    # Python execution tool
    python_tool = Tool(
        name="python_run",
        func=python_code_executor,
        description="Executes Python code for data analysis and graph generation"
    )

    # Custom prompt
    prompt = load_prompt_template()

    # Agent setup
    agent = initialize_agent(
        tools=[python_tool],
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        prompt=prompt,
        output_parser=CustomAgentOutputParser(),
        verbose=True
    )

    # Interactive loop
    while True:
        query = input("Ask your question (or 'exit' to quit): ")
        if query.lower() == "exit":
            break

        if any(word in query.lower() for word in ["plot", "graph", "chart", "visualize"]):
            response = agent.invoke({"input": query})
        else:
            response = qa_chain.invoke({"query": query})

        print(response)


if __name__ == "__main__":
    main()
