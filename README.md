# 🌿 VayuMitra-AI: Urban Air Quality Assistant

**VayuMitra-AI** is a GenAI-powered, spatial, traffic, and fog-aware urban air quality assistant designed to help families and communities navigate severe winter smog. It combines real-time meteorological and air quality telemetry with Retrieval-Augmented Generation (RAG) grounded in WHO, CPCB, and MoHFW guidelines.

## ✨ Key Features
- **Live Telemetry & Fog Trapping Risk:** Fetches real-time `US AQI`, `PM2.5`, `PM10`, humidity, and wind speed via Open-Meteo CAMS & WAQI APIs.
- **Spatial Traffic & Smog Hotspot Map:** Highlights high-congestion/industrial bottlenecks vs. greener safer corridors across Chandigarh, Ludhiana, and Delhi NCR.
- **24-Hour Smog Curve & Clean Air Window:** Identifies the safest daytime dispersion window (`12:00 PM – 4:00 PM`) to minimize lung exposure.
- **Quantified Impact Calculator:** Calculates daily and monthly $\text{CO}_2$ savings and $\text{PM}_{2.5}$ inhalation reduction when switching to public transport and off-peak travel.
- **Evidence-Grounded GenAI & Follow-Up Chat:** Uses `gemini-3.8-flash` + FAISS vector search over official health/air-quality PDFs to generate tailored routines, budget-friendly DIY indoor air hacks, and interactive Q&A.

## 🛠️ Tech Stack
- **Frontend:** Streamlit
- **GenAI & RAG:** Google GenAI SDK (`gemini-3.8-flash`), LangChain, FAISS, HuggingFace Embeddings (`all-MiniLM-L6-v2`)
- **Data & Visualization:** Open-Meteo Air Quality & Weather APIs, WAQI API, Pandas, Matplotlib

## 🚀 Run Locally
```bash
git clone (https://github.com/Deeksha302/-VayuMitra-AI-Urban-Air-Quality-Assistant.git)
cd VayuMitra-AI
pip install -r requirements.txt
streamlit run app.py
