from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_community.chat_models import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
# from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
# from langchain.agents import  AgentExecutor
from tools import search_tool, wiki_tool, save_tool
from langchain_classic.agents import create_tool_calling_agent,AgentExecutor
load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a research assistant that helps generate research papers.
Use the available tools to search for information and gather sources.
After gathering information, provide a comprehensive response about the topic."""),
    ("human", "{input}"),
     
     ("placeholder", "{agent_scratchpad}")
])

tools = [search_tool, wiki_tool, save_tool]
agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

query = input("What can i help you research? ")
raw_response = agent_executor.invoke({"input": query})

try:
    # Create a formatted response
    output_text = raw_response.get("output", "")
    structured_response = ResearchResponse(
        topic=query,
        summary=output_text,
        sources=[],
        tools_used=[]
    )
    print(structured_response)
except Exception as e:
    print("Error processing response:", e)
    print("Raw Response -", raw_response)

# response = llm.invoke("What is the capital of France?")
# print(response)