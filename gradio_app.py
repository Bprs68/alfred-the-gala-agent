import gradio as gr
from app import alfred
from langchain_core.messages import HumanMessage, AIMessage

def chat_alfred(message, history):
    """
    Function to handle chat interactions with Alfred.
    history is a list of [user_message, assistant_message] pairs.
    """
    # Convert history to LangChain message format
    messages = []
    
    for msg in history:
        # Handle new Gradio format (list of dicts)
        if isinstance(msg, dict):
            if msg.get("role") == "user":
                messages.append(HumanMessage(content=msg.get("content")))
            elif msg.get("role") == "assistant":
                messages.append(AIMessage(content=msg.get("content")))
        # Handle old Gradio format (list of lists/tuples)
        elif isinstance(msg, (list, tuple)) and len(msg) == 2:
            user_msg, assistant_msg = msg
            if user_msg:
                messages.append(HumanMessage(content=user_msg))
            if assistant_msg:
                messages.append(AIMessage(content=assistant_msg))
    
    # Add the current user message
    messages.append(HumanMessage(content=message))
    
    # Run the agent
    response = alfred.invoke({"messages": messages})
    
    # The last message in the response is Alfred's reply
    return response['messages'][-1].content

# Create the Gradio interface
with gr.Blocks(fill_height=True, theme="soft") as demo:
    gr.ChatInterface(
        fn=chat_alfred,
        title="🎩 Alfred: Agentic Gala Planner",
        description="I am Alfred, your agentic assistant for gala planning. I can search for guest info, check weather, and more.",
        examples=[
            "Tell me about Lady Ada Lovelace.",
            "What's the weather like in London today?",
            "Who is the most popular model by 'huggingface'?",
            "Help me plan a superhero themed gala!"
        ],
    )

if __name__ == "__main__":
    demo.launch(share=False)
