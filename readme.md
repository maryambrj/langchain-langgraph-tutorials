# Introduction to LangChain and LangGraph

**Author:** Maryam Berijanian  
**Platform:** Google Colab  
**Last Updated:** November 2026

Part 1: <a href="https://colab.research.google.com/drive/1IwRz9NSRXB7jXWHlyI5LQEg7sVYErpQZ?usp=sharing" target="_blank" rel="noopener">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab">
</a>

Part 2: <a href="https://colab.research.google.com/drive/1Tbw920CIAkIQWxcj7rVhmUZKGCWcvq_G#scrollTo=006b3dd724af" target="_blank" rel="noopener">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab">
</a>

> **New to AI Agents, LangChain, or LangGraph?** Start with our 2-minute visual primer: **[`intro_crash_course.md`](intro_crash_course.md)**.

This two-part hands-on workshop introduces students, researchers, and developers to building AI applications and autonomous agents using **LangChain** and **LangGraph**.



**Features**:
* **Personalized Colab Form Widgets (`#@param`)**: Users can customize inputs.
* **Hinge-Line Micro-Puzzles (`TODO` + `assert`)**: Targeted 1-to-3 line coding challenges that are verified automatically by `assert` checks and include **💡 Solution** cells.
* **Capstones**: Part 1 concludes with a **Live ArXiv Study-Guide & Flashcard Extractor**, and Part 2 with a **University Course Survival Copilot** combining RAG, grade math, and Human-in-the-Loop email approval.

---

## Learning Objectives

By completing the notebook, users will be able to:
1. Distinguish between stateless LLM calls, sequential prompt chains, declarative **LCEL** pipelines, and stateful **LangGraph** workflows.
2. Extract typed Python objects from unstructured text.
3. Implement dynamic control flow using **conditional edges** (routing) and **cyclic graphs** (iterative loops).
4. Build custom external tools connecting LLMs to live REST APIs (Open-Meteo weather, Wikipedia, and ArXiv research papers).
5. Ground LLM responses in private documents using **Retrieval-Augmented Generation (RAG)** with Hugging Face embeddings and **FAISS**.
6. Add multi-turn conversational memory and **Human-in-the-Loop (HITL)** safety gates.

---

## Prerequisites & Quick Setup (Google Colab)

### Prerequisites
* Basic familiarity with Python.
* A standard Google account with access to [Google Colab](https://colab.research.google.com/).  
(Tip: Students and educators can claim **Google Colab Pro for free** at [colab.research.google.com/signup](https://colab.research.google.com/signup).)

### Step 1: Save Your Own Copy
Before editing either notebook in Google Colab, click **`File -> Save a copy in Drive`**. Both parts include setup cells, so Part 2 runs even if your Colab runtime in Part 1 resets.

### Step 2: Configure One Free Model Provider

| Provider | Cost | Colab Runtime | Native Tool Calling | Recommended Use |
| :--- | :--- | :--- | :--- | :--- |
| **1. `gemini` (Primary)** | **Free Tier** | Standard CPU | ✅ Full Support | **Best for Part 1 & Part 2** |
| **2. `huggingface` (Local)** | **Free** | Free **T4 GPU** | ⚠️ Limited (Best for Part 1 & RAG) | **Zero-API-Key Local Fallback** |
| **3. `openai` (Optional)** | Paid API | Standard CPU | ✅ Full Support | Optional alternative (`gpt-4o-mini`) |

#### Setting Up Option 1: Gemini Free Tier (Recommended)
1. Open Google Colab and click the **🔑 (Secrets)** icon in the left sidebar.
2. Click **"Import key from Google AI Studio"** (or generate a free key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)).
3. Name the secret **`GEMINI_API_KEY`** and toggle **Notebook access** to **ON**.

#### Setting Up Option 2: Zero-Key Local Hugging Face Model (`Qwen/Qwen2.5-3B-Instruct`)
1. Go to **`Runtime -> Change runtime type -> T4 GPU`**.
2. Set `MODEL_PROVIDER = "huggingface"` in the setup cell.  
*(Note: Part 1 runs 100% locally on `huggingface`; Part 2's multi-tool ReAct agent and Capstone require native `.bind_tools()` via `gemini` or `openai`.)*

---

## References & Further Learning

1. **[LangChain Academy](https://academy.langchain.com/courses/intro-to-langgraph)** — Free official LangGraph courses (<https://github.com/langchain-ai/langchain-academy>)
2. **[LangGraph Documentation: Persistence & Human-in-the-Loop](https://langchain-ai.github.io/langgraph/how-tos/human_in_the_loop/wait-user-input/)**
3. **[LangChain Conceptual Guides (LCEL, Structured Outputs, Tools, RAG)](https://python.langchain.com/docs/concepts/)**
4. **[A Hands-On Guide to Building Intelligent Systems](https://docs.google.com/document/d/1rsaK53T3Lg5KoGwvf8ukOUvbELRtH-V0LnOIFDxBryE/preview?tab=t.0)** — Antonio Gulli
5. **[Prof. Mohammad Ghassemi — AI Agents Lectures](https://www.youtube.com/@ghassemi)**