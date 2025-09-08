from langchain.agents.agent import AgentOutputParser, AgentAction, AgentFinish
import json
import re

class CustomAgentOutputParser(AgentOutputParser):
    def parse(self, text: str):
        try:
            json_text = re.search(r"\{.*\}", text, re.DOTALL).group()
            output = json.loads(json_text)
            if output["type"] == "text":
                return AgentFinish(return_values={"output": output["content"]}, log=text)
            elif output["type"] == "graph":
                return AgentAction(tool="python_run", tool_input=output["content"], log=text)
            else:
                return AgentFinish(return_values={"output": "Could not understand the output type."}, log=text)
        except Exception:
            return AgentFinish(return_values={"output": text.strip()}, log=text)
