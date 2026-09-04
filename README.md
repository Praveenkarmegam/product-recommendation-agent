# Product Recommendation Agent

A sophisticated AI-powered agent.

This agent takes natural language user preferences as input, parses them to understand constraints like budget and required features, and returns an ordered list of personalized product recommendations using a hybrid semantic and keyword-based filtering approach.

## 🚀 Features
- **Natural Language Understanding**: Understands conversational user inputs and extracts nuanced preferences.
- **Hybrid Recommendation Engine**: Uses both `sentence-transformers` for semantic similarity and keyword-based matching for robust results.
- **Explainable AI**: Generates a natural language rationale for *why* each product was recommended.
- **Cold-Start Ready**: Can make recommendations immediately based purely on the user's explicit input prompt without relying on historical interaction data.

## 📦 Setup Instructions

1. **Clone the repository** (or navigate to the project directory):
   ```bash
   cd product-recommendation-agent
   ```

2. **Create a Virtual Environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**:
   Copy the example environment file and add your Gemini API key.
   ```bash
   cp .env.example .env
   ```
   Open `.env` and replace `your_gemini_api_key_here` with a valid Google Gemini API key.

## 🏃 Running the Agent

To run the agent interactively in your terminal, simply execute:

```bash
python app.py
```

You can type in natural language queries like:
- *"I work from home and need a comfortable setup. Looking for a good ergonomic chair cushion, a large desk mat, and maybe a light for my monitor to reduce eye strain. My budget is around 6000 rupees total."*
- *"I'm a fitness enthusiast who runs every morning. I want some wireless earbuds that won't fall out or get damaged by sweat."*

Type `exit` or `quit` to end the session.

## 📂 Deliverables Overview
- **Product Catalogue**: Located in `data/products.csv`.
- **Sample User Profiles**: Located in `data/users.json`. Contains 4 diverse personas (Work from home, Fitness, Gamer, Traveler).
- **Sample Output**: A sample terminal transcript showing inputs, internal reasoning, and final outputs is available in `output/sample_transcript_U001.txt`.
- **Codebase**: The logic is structured into modular components inside the `src/` directory.

## ⚖️ Tradeoff Notes & Design Choices

**1. Model / Approach Choice:**
I chose a **Hybrid Semantic + Keyword Recommender** approach combined with an **LLM (Gemini 3.7 Flash)**.
- *Why Semantic?* `sentence-transformers` allows the agent to understand synonyms and conceptual relationships (e.g., mapping "workout" to "fitness") without rigid tagging.
- *Why an LLM?* The LLM is used to parse unstructured user input into a structured preference dictionary (budget, categories, keywords) and to generate human-readable explanations for the final recommendations.

**2. Limitations & Tradeoffs:**
- *Latency vs. Accuracy:* Using a local embedding model (`sentence-transformers`) for product matching ensures lower latency and no API costs for the similarity search, but limits the 'reasoning' capabilities compared to passing the entire catalogue to a massive LLM. 
- *Statelessness:* The agent currently treats each query independently and doesn't store session state or conversational context across prompts.

**3. What I'd Improve with More Time:**
- **Vector Database**: For a larger catalogue (e.g., 100,000+ items), computing cosine similarities in memory using NumPy/scikit-learn would bottleneck. I would migrate to a proper vector database like Pinecone or ChromaDB.
- **Conversational Memory**: Add a multi-turn memory system so users could say "Actually, show me cheaper options" as a follow-up.
- **Evaluation Pipeline**: Implement an automated LLM-as-a-judge evaluation suite to test the quality of recommendations against a golden dataset of queries.

---

⭐ **If you find this project useful or interesting, please consider giving it a star on GitHub!** ⭐