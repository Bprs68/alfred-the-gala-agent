from numpy.testing import verbose
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage
from langgraph.prebuilt import ToolNode
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import tools_condition
from langchain_ollama import ChatOllama
from tools import guest_info_tool, get_weather_info, search_tool, hub_stats_tool

# initialize the model
llm = ChatOllama(model="kimi-k2:1t-cloud", temperature=0.7, verbose=True)

tools = [guest_info_tool, get_weather_info, search_tool, hub_stats_tool]

chat_with_tools = llm.bind_tools(tools)

# Generate the AgentState and Agent Graph
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


# initialize agent
def assistant(state: AgentState):
    return {
        "messages": chat_with_tools.invoke(state["messages"])
    }

# the graph

builder = StateGraph(AgentState)

# define nodes: these do the work
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

# Define edges: these determine how the control flow moves
builder.add_edge(START, "assistant")
builder.add_conditional_edges(
    "assistant",
    # If the latest message requires a tool, route to tools
    # Otherwise, provide a direct response
    tools_condition,
)
builder.add_edge("tools", "assistant")
alfred = builder.compile()


if __name__ == "__main__":
    # First interaction
    response = alfred.invoke({"messages": [HumanMessage(content="Tell me about 'Lady Ada Lovelace'. What's her background and how is she related to me?")]})


    print("🎩 Alfred's Response:")
    print(response['messages'][-1].content)
    print()

    # Second interaction (referencing the first)
    response = alfred.invoke({"messages": response["messages"] + [HumanMessage(content="What projects is she currently working on?")]})

    print("🎩 Alfred's Response:")
    print(response['messages'][-1].content)