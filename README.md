# 🎩 Alfred: Your Agentic Gala Planning Assistant

Alfred is a sophisticated AI Agent built with **LangGraph** and **LangChain**. It's designed to assist with organized gala planning by leveraging Retrieval-Augmented Generation (RAG) for guest lists, real-time web searching, and specialized utility tools.

This project was developed as part of the [**Hugging Face AI Agents Course**](https://huggingface.co/learn/agents-course/en/unit0/introduction).

## 🚀 Key Features

- **Agentic Workflow**: Uses LangGraph to manage complex multi-turn conversations and stateful interactions.
- **RAG-Powered Guest Intelligence**: Efficient vector search using **FAISS** to retrieve detailed guest information from the `agents-course/unit3-invitees` dataset.
- **Persistent Vector Store**: Automatically saves and loads FAISS indices to disk, avoiding redundant embedding calculations.
- **Smart Model Loading**: Implements a Singleton pattern for embedding models, ensuring minimal VRAM/RAM usage.
- **Multi-Tool Integration**:
    - `guest_info_tool`: Semantic search through guest biographies and relations.
    - `search_tool`: Real-time web search via DuckDuckGo.
    - `get_weather_info`: Dynamic weather updates for event planning.
    - `hub_stats_tool`: Real-time Hugging Face Hub analytics.

## 🛠️ Technology Stack

- **Orchestration**: LangGraph, LangChain
- **LLM**: Ollama (`kimi-k2:1t-cloud`)
- **Embeddings**: Hugging Face (`all-MiniLM-L6-v2`)
- **Vector Store**: FAISS
- **Data**: Hugging Face Datasets

## 📁 Project Structure

- `app.py`: The entry point. Defines the LangGraph state machine, nodes, and edges.
- `tools.py`: Defines the high-level tools available to the agent.
- `retrievers.py`: Contains the `VectorStoreManager` class, handling all RAG logic, index persistence, and singleton embedding initialization.
- `guest_details_index/`: Local directory where FAISS saves serialized vector data.

## ⚙️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Bprs68/alfred-the-gala-agent.git
   cd GALA_Agent
   ```

2. **Set up Virtual Environment**:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```

3. **Install Dependencies**:
   Please ensure you have `requirements.txt` in the root directory and install it using:
   ```bash
   pip install -r requirements.txt
   ```

4. **Ensure Ollama is running**:
   Make sure you have Ollama installed and the model downloaded:
   ```bash
   ollama pull kimi-k2:1t-cloud
   ```

## 📖 Usage

Run the agent in terminal with:
```bash
python app.py
```

Or launch the **Gradio Web Interface**:
```bash
python gradio_app.py
```

Alfred can handle complex queries like:
- *"Tell me about Lady Ada Lovelace. What is her background and how is she related to me?"*
- *"What's the weather like in Paris? We need to know for the outdoor gala section."*
- *"Who is the most popular model developer on Hugging Face?"*

## 🧠 Technical Highlights

### Semantic Search Persistence
The project uses a custom `VectorStoreManager` that checks for a local FAISS index before reaching out to the Hugging Face Hub. If an index exists, it loads instantly in `cpu` mode, making the agent feel faster on subsequent runs.

### Shared Embeddings (Singleton)
To prevent memory bloat, all vector store managers share a single instance of the embedding model. This is critical when scaling to multiple RAG sources (e.g., Guests, Schedule, Venue Specs).

### Sample Run

<video controls src="Gala Agent Workflow.mp4" title="Title"></video>
<video controls src="Agentic Gala Planner UI.mp4" title="Title"></video>
---
*Created as part of the Hugging Face AI Agents Course.*
