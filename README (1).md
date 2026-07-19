# 🤖 Multi Agents System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white" alt="Python Version"/>
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"/>
  <img src="https://img.shields.io/badge/Status-Active-brightgreen" alt="Status"/>
  <img src="https://img.shields.io/badge/PRs-Welcome-orange.svg" alt="PRs Welcome"/>
  <img src="https://img.shields.io/badge/Build-Passing-success" alt="Build"/>
</p>

<p align="center">
  A modular, Python-based <b>Multi-Agent System</b> where collaborative AI agents work together to plan, reason, and execute tasks through a structured pipeline.
</p>

---

## 📖 Project Description

**Multi Agents System** is a lightweight, extensible framework for building applications powered by multiple cooperating AI agents. Each agent specializes in a portion of the problem — reasoning, tool usage, or task orchestration — and they communicate through a shared pipeline to deliver a final result.

The project is designed with **modularity** in mind, separating agent logic, tool integrations, execution flow, and the processing pipeline into distinct, easy-to-maintain components.

---

## ✨ Key Features

- 🧠 **Multi-Agent Collaboration** — Multiple specialized agents work together to solve complex tasks.
- 🧩 **Modular Architecture** — Clear separation between agents, tools, pipeline, and app logic.
- 🔧 **Tool Integration** — Agents can call external tools/functions to extend their capabilities.
- ⚙️ **Configurable Pipeline** — Easily customize how tasks flow between agents.
- 🔐 **Environment-based Configuration** — Secrets and settings managed via `.env`.
- 🚀 **Simple Entry Point** — Run the entire system with a single command.
- 📦 **Lightweight Dependencies** — Minimal setup to get started quickly.

---

## 🏗️ Project Architecture

```mermaid
flowchart TD
    A[👤 User Input] --> B[app.py - Entry Point]
    B --> C[pipeline.py - Orchestration]
    C --> D[agents.py - Agent Logic]
    D --> E[tools.py - Tool Integrations]
    E --> D
    D --> C
    C --> F[✅ Final Output]
```

**Flow Overview:**
1. The user submits a task via `app.py`.
2. `pipeline.py` orchestrates the overall execution flow.
3. `agents.py` defines agent roles, reasoning, and collaboration logic.
4. `tools.py` provides external functions/utilities the agents can call.
5. The final, aggregated result is returned to the user.

---

## 📁 Folder Structure

```
multi_agents_system/
├── app.py              # 🚀 Main entry point to run the application
├── agents.py            # 🤖 Agent definitions and collaboration logic
├── pipeline.py           # ⚙️ Task orchestration and processing pipeline
├── tools.py              # 🔧 External tool integrations used by agents
├── requirements.txt       # 📦 Project dependencies
├── .env                  # 🔐 Environment variables (not committed)
└── README.md             # 📘 Project documentation
```

---

## 🛠️ Technologies Used

| Category            | Technology                     |
|----------------------|---------------------------------|
| Language             | Python 3.9+                    |
| Agent Framework      | Custom / LLM-based Agent Logic |
| Environment Config   | python-dotenv                  |
| Dependency Management| pip / requirements.txt         |
| Version Control      | Git & GitHub                   |

> Update this table with the exact libraries (e.g., OpenAI, LangChain, CrewAI) used in `requirements.txt`.

---

## ⚙️ Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/multi_agents_system.git
cd multi_agents_system
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🔐 Environment Variables

Create a `.env` file in the root directory and add the following variables:

```env
# API Keys
OPENAI_API_KEY=your_api_key_here

# Application Settings
DEBUG=True
ENVIRONMENT=development

# Agent Configuration
MAX_AGENT_ITERATIONS=5
```

> ⚠️ **Never commit your `.env` file.** Add it to `.gitignore` to keep your credentials safe.

---

## ▶️ How to Run

Run the application using:

```bash
python app.py
```

The system will initialize the pipeline, activate the configured agents, and begin processing the given task.

---

## 💡 Example Usage

```python
from pipeline import run_pipeline

task = "Research the latest trends in AI and summarize them."
result = run_pipeline(task)

print(result)
```

**Sample Output:**
```
🧠 Agent 1 (Researcher): Gathering relevant data...
🔧 Agent 2 (Tool Executor): Fetching sources...
📝 Agent 3 (Summarizer): Compiling final summary...

✅ Final Result:
"Recent AI trends include multi-agent orchestration, retrieval-augmented
generation, and increased focus on autonomous tool use."
```

---

## 🚧 Future Improvements

- [ ] Add support for parallel agent execution
- [ ] Integrate a web-based UI for task submission
- [ ] Add logging and monitoring dashboard
- [ ] Support for additional LLM providers
- [ ] Implement persistent memory for agents
- [ ] Add unit and integration tests

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a new branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m "Add your feature"`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

Please make sure to update tests and documentation as appropriate.

---

## 📄 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Sanjana**
Full-Stack Developer

<p>
  <img src="https://img.shields.io/badge/GitHub-Follow-181717?logo=github" alt="GitHub"/>
</p>

---

<p align="center">Made with ❤️ and Python</p>
