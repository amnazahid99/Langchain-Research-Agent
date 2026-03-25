# Research AI Agent

## Project Description

An AI-powered research assistant built with LangChain, LangGraph, and Ollama. It leverages multiple data sources to gather and synthesize information on any topic, featuring human-in-the-loop approval for tool calls and persistent conversation memory.

## Tech Stack

- **Language Model**: Ollama (minimax-m2.5:cloud)
- **Agent Framework**: LangGraph with checkpointer for memory
- **Tools**: LangChain community tools for search APIs
- **Middleware**: Custom retry, error handling, and rate limiting

## Features

- **Multi-Source Research**: Searches across web, Wikipedia, and academic papers
- **Human-in-the-Loop**: Approve or reject tool calls before execution
- **Conversation Memory**: Maintains context across sessions
- **Middleware**: Retry logic, error handling, and tool call limiting
- **Interactive CLI**: Colorful banner and chat interface

## Requirements

- Python 3.11+
- Ollama running locally with `minimax-m2.5` model

## Installation

```bash
# Install dependencies using uv
uv sync
```

Or using pip:

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Configuration

Create a `.env` file:

```env
MODEL_NAME=minimax-m2.5
TEMPERATURE=0.7
MAX_TURNS=5
```

## Usage

```bash
python research_agent.py
```

Type your research question when prompted. Enter `quit`, `exit`, or `q` to stop.

## Project Structure

```
.
├── agent.py          # Basic agent setup
├── research_agent.py # Full research agent with tools
├── pyproject.toml    # Project metadata
├── uv.lock           # Locked dependencies
└── requirements.txt  # Dependencies
```

## Tools

| Tool | Description |
|------|-------------|
| Web Search | DuckDuckGo search for current information |
| Wikipedia | Encyclopedia-style articles |
| arXiv | Academic papers and research |
| DateTime | Current date and time |