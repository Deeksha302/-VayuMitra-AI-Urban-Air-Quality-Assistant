import os
from datetime import datetime
import pandas as pd
import streamlit as st
import requests
import matplotlib.pyplot as plt
from google import genai
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# ---------------------------------------------------------
# 1. Page Config & Clear Problem-Aligned Title
# ---------------------------------------------------------
st.set_page_config(
    page_title="VayuMitra-AI | Urban Air Quality Assistant",
    page_icon="🌿",
    layout="wide",
)

st.title("🌿 VayuMitra-AI: Urban Air Quality Assistant")
st.markdown(
    "**Spatial, Traffic & Fog-Aware Winter Smog Navigator** • "
    "Real-Time Telemetry • Safe Travel Windows • Evidence-Grounded GenAI (WHO / CPCB / MoHFW)"
)

# ---------------------------------------------------------
# 2. Session State Initialization
# ---------------------------------------------------------
if "plan_generated" not in st.session_state:
    st.session_state.plan_generated = False
if "telemetry_cache" not in st.session_state:
    st.session_state.telemetry_cache = None
if "generated_plan" not in st.session_state:
    st.session_state.generated_plan = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------------------------------------------------
# 3. Sidebar Setup (Supports Streamlit Secrets & Env Vars)
# ---------------------------------------------------------
st.sidebar.header("⚙️ API Keys & Family Profile")

default_gemini_key = os.environ.get("GEMINI_API_KEY", "")
default_waqi_key = os.environ.get("WAQI_API_KEY", "")
try:
    if "GEMINI_API_KEY" in st.secrets:
        default_gemini_key = st.secrets["GEMINI_API_KEY"]
    if "WAQI_API_KEY" in st.secrets:
        default_waqi_key = st.secrets["WAQI_API_KEY"]
except Exception:
    pass

gemini_api_key = st.sidebar.text_input(
    "1. Google Gemini API Key (Required)",
    type="password",
    value=default_gemini_key,
)
waqi_api_key = st.sidebar.text_input(
    "2. WAQI Live AQI Token (Optional)",
    type="password",
    value=default_waqi_key,
)

city_zones = {
    "Chandigarh": {
        "center": (30.7333, 76.7794),
        "waqi": "chandigarh",
        "zones": [
            {"name": "Tribune Chowk NH-5", "lat": 30.7138, "lon": 76.7885, "factor": 1.32, "traffic": "Very High Traffic", "fog": "Dense Smog", "type": "Avoid - Heavy Traffic", "color": "#FF0000"},
            {"name": "Industrial Area Phase I", "lat": 30.7061, "lon": 76.8013, "factor": 1.36, "traffic": "High Trucks", "fog": "Heavy Haze", "type": "Avoid - Industrial Zone", "color": "#FF0000"},
            {"name": "Sector 43 Bus Stand", "lat": 30.7194, "lon": 76.7445, "factor": 1.22, "traffic": "High Buses", "fog": "Moderate Fog", "type": "Avoid - Bus Exhaust", "color": "#FFA500"},
            {"name": "Sector 17 Plaza", "lat": 30.7415, "lon": 76.7821, "factor": 0.80, "traffic": "Vehicle-Free", "fog": "Light Haze", "type": "Safer - Pedestrian Core", "color": "#00CC00"},
            {"name": "Sukhna Lake Belt", "lat": 30.7421, "lon": 76.8188, "factor": 0.65, "traffic": "Very Low", "fog": "Clearer Air", "type": "Safer - Green Zone", "color": "#00CC00"},
        ],
    },
    "Ludhiana, Punjab": {
        "center": (30.9010, 75.8573),
        "waqi": "ludhiana",
        "zones": [
            {"name": "Focal Point Industrial", "lat": 30.8825, "lon": 75.9189, "factor": 1.38, "traffic": "High Trucks", "fog": "Dense Industrial Smog", "type": "Avoid - Industrial Zone", "color": "#FF0000"},
            {"name": "Sherpur Chowk NH-44", "lat": 30.8872, "lon": 75.8911, "factor": 1.32, "traffic": "Severe Highway Jam", "fog": "Dense Fog + Smoke", "type": "Avoid - Highway Bottleneck", "color": "#FF0000"},
            {"name": "Bharat Nagar Chowk", "lat": 30.9035, "lon": 75.8330, "factor": 1.24, "traffic": "Heavy City Traffic", "fog": "Moderate Smog", "type": "Avoid - High Congestion", "color": "#FFA500"},
            {"name": "Sarabha Nagar", "lat": 30.8887, "lon": 75.8224, "factor": 0.84, "traffic": "Moderate", "fog": "Light Mist", "type": "Moderate Risk", "color": "#FFA500"},
            {"name": "PAU Campus Green Zone", "lat": 30.9041, "lon": 75.8066, "factor": 0.68, "traffic": "Low Traffic", "fog": "Cleaner Air", "type": "Safer - Dense Trees", "color": "#00CC00"},
        ],
    },
    "Delhi (NCR)": {
        "center": (28.6139, 77.2090),
        "waqi": "delhi",
        "zones": [
            {"name": "Anand Vihar Terminal", "lat": 28.6469, "lon": 77.3160, "factor": 1.38, "traffic": "Severe Bus/Truck Jam", "fog": "Thick Toxic Smog", "type": "Avoid - Extreme Hotspot", "color": "#FF0000"},
            {"name": "Okhla Industrial Phase II", "lat": 28.5355, "lon": 77.2732, "factor": 1.32, "traffic": "High Commercial", "fog": "Dense Smog", "type": "Avoid - Industrial Smog", "color": "#FF0000"},
            {"name": "ITO Arterial Junction", "lat": 28.6289, "lon": 77.2405, "factor": 1.25, "traffic": "Bumper-to-Bumper", "fog": "Heavy Haze", "type": "Avoid - High Congestion", "color": "#FFA500"},
            {"name": "Dwarka Sector 8", "lat": 28.5733, "lon": 77.0659, "factor": 0.88, "traffic": "Moderate", "fog": "Moderate Fog", "type": "Moderate Risk", "color": "#FFA500"},
            {"name": "Lodhi Garden Belt", "lat": 28.5931, "lon": 77.2197, "factor": 0.70, "traffic": "Low Traffic", "fog": "Light Mist", "type": "Safer - Green Cover", "color": "#00CC00"},
        ],
    },
}

selected_city = st.sidebar.selectbox("Select City", list(city_zones.keys()))
health_status = st.sidebar.selectbox(
    "Family Health Profile",
    ["Healthy Adults", "Asthma / COPD Patient", "Children / Elderly (60+)"],
)
indoor_setup = st.sidebar.selectbox(
    "Home Air Setup",
    ["No Air Purifier (DIY Hacks Needed)", "HEPA Air Purifier Available"],
)
commute_mode = st.sidebar.selectbox(
    "Primary Commute",
    ["Petrol/Diesel Car", "Two-Wheeler (Bike/Scooter)", "Public Transport (Bus/Metro)"],
)
commute_km = st.sidebar.slider("Daily Round-Trip Distance (km)", 2, 50, 15)


# ---------------------------------------------------------
# 4. Vector DB (RAG over docs/ PDFs)
# ---------------------------------------------------------
@st.cache_resource
def load_vector_db():
    if not os.path.exists("docs") or len(os.listdir("docs")) == 0:
        return None
    loader = PyPDFDirectoryLoader("docs")
    documents = loader.load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150
    ).split_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.from_documents(chunks, embeddings)


# ---------------------------------------------------------
# 5. Live Telemetry Fetcher
# ---------------------------------------------------------
def get_telemetry(lat, lon, waqi_slug, token):
    aqi, pm25, pm10, temp, hum, wind = 310, 165.0, 260.0, 14.0, 84, 4.5
    live = False
    src = "Representative Winter Smog Profile"

    if token:
        try:
            r = requests.get(
                f"https://api.waqi.info/feed/{waqi_slug}/?token={token.strip()}",
                timeout=8,
            ).json()
            if r.get("status") == "ok":
                d = r["data"]
                aqi = d.get("aqi", aqi)
                iaqi = d.get("iaqi", {})
                pm25 = iaqi.get("pm25", {}).get("v", pm25)
                pm10 = iaqi.get("pm10", {}).get("v", pm10)
                temp = iaqi.get("t", {}).get("v", temp)
                hum = iaqi.get("h", {}).get("v", hum)
                wind = iaqi.get("w", {}).get("v", wind)
                live = True
                src = f"WAQI Live Govt Station ({d.get('city', {}).get('name', waqi_slug)})"
        except Exception:
            pass

    try:
        aq_r = requests.get(
            f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}&longitude={lon}&current=pm10,pm2_5,us_aqi",
            timeout=8,
        )
        wx_r = requests.get(
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,wind_speed_10m",
            timeout=8,
        )
        if aq_r.status_code == 200 and not live:
            c = aq_r.json()["current"]
            aqi = c.get("us_aqi", aqi)
            pm25 = c.get("pm2_5", pm25)
            pm10 = c.get("pm10", pm10)
            live = True
            src = "Open-Meteo CAMS Live Satellite Telemetry"
        if wx_r.status_code == 200:
            w = wx_r.json()["current"]
            temp = w.get("temperature_2m", temp)
            hum = w.get("relative_humidity_2m", hum)
            wind = w.get("wind_speed_10m", wind)
    except Exception:
        pass

    hours = [f"{h:02d}:00" for h in range(24)]
    mult = [
        1.1, 1.2, 1.25, 1.3, 1.35, 1.4, 1.5, 1.6, 1.55, 1.35, 1.15, 0.95,
        0.8, 0.7, 0.65, 0.68, 0.8, 0.95, 1.15, 1.3, 1.4, 1.45, 1.35, 1.2,
    ]
    hourly_pm = [round(float(pm25) * m, 1) for m in mult]
    return {
        "aqi": aqi,
        "pm25": pm25,
        "pm10": pm10,
        "temp": temp,
        "hum": hum,
        "wind": wind,
        "hours": hours,
        "hourly_pm": hourly_pm,
        "is_live": live,
        "src": src,
        "updated_at": datetime.now().strftime("%I:%M %p"),
    }


# ---------------------------------------------------------
# 6. Trigger Generation & Cache in Session State
# ---------------------------------------------------------
if st.button("🔍 Generate VayuMitra Spatial, Fog & Health Plan", type="primary"):
    if not gemini_api_key:
        st.error("Please enter your Google Gemini API Key in the left sidebar first!")
    else:
        info = city_zones[selected_city]
        lat, lon = info["center"]
        t_data = get_telemetry(lat, lon, info["waqi"], waqi_api_key)
        st.session_state.telemetry_cache = t_data
        st.session_state.chat_history = []  # Reset chat on new city/profile run

        aqi, pm25, pm10 = t_data["aqi"], t_data["pm25"], t_data["pm10"]
        temp, hum, wind = t_data["temp"], t_data["hum"], t_data["wind"]
        hourly_pm = t_data["hourly_pm"]
        fog_status = (
            "Dense Fog & Smog Trapping"
            if (hum >= 80 and wind < 8)
            else ("Moderate Mist" if hum >= 65 else "Clear Air")
        )

        co2_map = {
            "Petrol/Diesel Car": 170,
            "Two-Wheeler (Bike/Scooter)": 65,
            "Public Transport (Bus/Metro)": 25,
        }
        current_co2_kg = round((co2_map[commute_mode] * commute_km) / 1000, 2)
        metro_co2_kg = round((25 * commute_km) / 1000, 2)
        co2_saved_kg = max(0.0, round(current_co2_kg - metro_co2_kg, 2))
        pm25_saved_ug = round((hourly_pm[8] - (hourly_pm[13] * 0.1)) * 0.6, 1)

        with st.spinner("Analyzing WHO/CPCB guidelines and generating tailored routine..."):
            rag_context = ""
            try:
                db = load_vector_db()
                if db:
                    docs = db.similarity_search(
                        f"winter smog PM2.5 {health_status} indoor air quality hacks {indoor_setup}",
                        k=3,
                    )
                    rag_context = "\n\n".join([d.page_content for d in docs])
            except Exception:
                pass

            client = genai.Client(api_key=gemini_api_key.strip())
            prompt = f"""
You are VayuMitra-AI, an Urban Air Quality Assistant helping families survive severe winter smog.
Generate a clear, structured, practical plan based on:
- City: {selected_city} | Live US AQI: {aqi} | PM2.5: {pm25} µg/m³ | PM10: {pm10} µg/m³
- Weather: {temp}°C, Humidity {hum}%, Wind {wind} km/h ({fog_status})
- Family Health Profile: {health_status}
- Home Air Setup: {indoor_setup}
- Daily Commute: {commute_mode} ({commute_km} km round-trip)
- Calculated Impact of Switching to Public Transport + Safe Window (12 PM - 4 PM): Saves {co2_saved_kg} kg CO2/day and ~{pm25_saved_ug} µg PM2.5 inhalation/day.

Reference Guidelines Context (WHO / CPCB / MoHFW):
{rag_context[:2500]}

Provide 4 concise sections:
1. **Low-Emission & Safe Daily Routine** (Morning, Safest 12-4 PM Window, Night)
2. **Budget-Friendly Indoor Air Quality Hacks** (tailored to '{indoor_setup}')
3. **Hotspot Avoidance & Commute Swap** (using the city's high-risk vs safer zones)
4. **Why Your Choices Matter** (explaining the direct health & community impact clearly)
"""
            try:
                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=prompt,
                )
                st.session_state.generated_plan = response.text
                st.session_state.plan_generated = True
            except Exception as e:
                st.error(f"Gemini API Error: {e}")

# ---------------------------------------------------------
# 7. Render Dashboard & Interactive Follow-Up Q&A
# ---------------------------------------------------------
if st.session_state.plan_generated and st.session_state.telemetry_cache:
    t_data = st.session_state.telemetry_cache
    info = city_zones[selected_city]
    aqi, pm25 = t_data["aqi"], t_data["pm25"]
    temp, hum, wind = t_data["temp"], t_data["hum"], t_data["wind"]
    hours, hourly_pm = t_data["hours"], t_data["hourly_pm"]

    fog_status = (
        "Dense Fog & Smog Trapping"
        if (hum >= 80 and wind < 8)
        else ("Moderate Mist" if hum >= 65 else "Clear Air")
    )

    if t_data["is_live"]:
        st.success(
            f"✅ **LIVE DATA CONNECTED** | Source: {t_data['src']} | Updated: {t_data['updated_at']}"
        )
    else:
        st.warning(f"⚠️ **Simulation Mode** | {t_data['src']}")

    # 1. KPI Metrics
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Live US AQI", aqi, "Severe" if aqi > 300 else "Poor")
    k2.metric("PM2.5 (µg/m³)", pm25, f"{round(float(pm25)/15, 1)}x WHO Limit")
    k3.metric("Fog & Humidity Risk", f"{hum}% RH", fog_status)
    k4.metric("Wind & Temp", f"{wind} km/h", f"{temp}°C")

    # 2. Spatial Hotspot Map & Bar Chart
    rows = []
    for z in info["zones"]:
        z_pm = round(float(pm25) * z["factor"], 1)
        rows.append(
            {
                "Road / Locality": z["name"],
                "lat": z["lat"],
                "lon": z["lon"],
                "PM2.5 (µg/m³)": z_pm,
                "Size": max(45, z_pm * 1.5),
                "Color": z["color"],
                "Traffic": z["traffic"],
                "Fog / Smog": z["fog"],
                "Status": z["type"],
            }
        )
    df_z = pd.DataFrame(rows)

    col_map, col_bar = st.columns([1.15, 1])
    with col_map:
        st.map(df_z, latitude="lat", longitude="lon", size="Size", color="Color", zoom=11, height=380)
    with col_bar:
        st.markdown("**📍 Road-Wise Pollution Graph (Where NOT to Go)**")
        fig1, ax1 = plt.subplots(figsize=(6, 3.2))
        fig1.patch.set_facecolor("#0E1117")
        ax1.set_facecolor("#0E1117")
        bars = ax1.barh(df_z["Road / Locality"], df_z["PM2.5 (µg/m³)"], color=df_z["Color"])
        ax1.invert_yaxis()
        ax1.set_xlabel("PM2.5 (µg/m³)", color="white", fontsize=9)
        ax1.tick_params(colors="white", labelsize=8)
        for spine in ["top", "right"]:
            ax1.spines[spine].set_visible(False)
        for spine in ["bottom", "left"]:
            ax1.spines[spine].set_color("#555555")
        for bar in bars:
            w = bar.get_width()
            ax1.text(
                w + 3,
                bar.get_y() + bar.get_height() / 2,
                f"{w}",
                va="center",
                color="white",
                fontsize=8,
                fontweight="bold",
            )
        st.pyplot(fig1)
        st.dataframe(
            df_z[["Road / Locality", "Traffic", "Fog / Smog", "Status"]],
            hide_index=True,
            use_container_width=True,
        )

    # 3. 24-Hour Smog & Fog Trend
    st.markdown("---")
    st.subheader("📉 24-Hour PM2.5 & Fog Trend (Best vs Worst Time to Travel)")
    fig2, ax2 = plt.subplots(figsize=(10, 2.8))
    fig2.patch.set_facecolor("#0E1117")
    ax2.set_facecolor("#0E1117")
    ax2.plot(hours, hourly_pm, color="#FF4B4B", marker="o", linewidth=2.5, markersize=5)
    ax2.fill_between(hours, hourly_pm, color="#FF4B4B", alpha=0.2)
    ax2.axvspan(12, 16, color="#00CC00", alpha=0.18, label="Safest Window (12 PM - 4 PM)")
    ax2.set_ylabel("PM2.5 (µg/m³)", color="white", fontsize=9)
    ax2.tick_params(axis="x", colors="white", labelsize=8, rotation=45)
    ax2.tick_params(axis="y", colors="white", labelsize=8)
    ax2.grid(True, linestyle="--", alpha=0.25, color="gray")
    ax2.legend(facecolor="#1E1E1E", labelcolor="white", fontsize=8)
    for spine in ["top", "right"]:
        ax2.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax2.spines[spine].set_color("#555555")
    st.pyplot(fig2)

    # 4. Quantified Impact Calculator
    st.markdown("---")
    st.subheader("📊 Direct Impact of Your Daily Choices")
    co2_map = {
        "Petrol/Diesel Car": 170,
        "Two-Wheeler (Bike/Scooter)": 65,
        "Public Transport (Bus/Metro)": 25,
    }
    current_co2_kg = round((co2_map[commute_mode] * commute_km) / 1000, 2)
    metro_co2_kg = round((25 * commute_km) / 1000, 2)
    co2_saved_kg = max(0.0, round(current_co2_kg - metro_co2_kg, 2))
    pm25_saved_ug = round((hourly_pm[8] - (hourly_pm[13] * 0.1)) * 0.6, 1)

    ic1, ic2, ic3 = st.columns(3)
    ic1.metric("Daily Commute CO₂", f"{current_co2_kg} kg/day", f"Save {co2_saved_kg} kg/day via Metro/Bus")
    ic2.metric("PM2.5 Lung Exposure Saved", f"{pm25_saved_ug} µg/day", "1 PM Window + N95 Mask")
    ic3.metric("Monthly CO₂ Reduction", f"{round(co2_saved_kg * 22, 1)} kg/mo", "22 Working Days")

    # 5. Evidence-Grounded GenAI Plan
    st.markdown("---")
    st.subheader("🤖 VayuMitra-AI Personalized Action & Indoor Hack Plan")
    st.markdown(st.session_state.generated_plan)

    # 6. Interactive Follow-Up Q&A Assistant
    st.markdown("---")
    st.subheader("💬 Ask VayuMitra Follow-Up Question")
    st.caption(
        f"Grounded in {selected_city}'s live telemetry (AQI {aqi}, PM2.5 {pm25} µg/m³) & WHO/CPCB guidelines."
    )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input(
        "e.g., Kya main subah 7 baje walk par ja sakta hoon? / Best indoor plants for bedroom?"
    )
    if user_q:
        st.session_state.chat_history.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("Checking local smog levels & guidelines..."):
                q_context = ""
                try:
                    db = load_vector_db()
                    if db:
                        q_docs = db.similarity_search(user_q, k=2)
                        q_context = "\n\n".join([d.page_content for d in q_docs])
                except Exception:
                    pass

                client = genai.Client(api_key=gemini_api_key.strip())
                chat_prompt = f"""
You are VayuMitra-AI, a concise, practical Urban Air Quality Assistant.
Current Context:
- City: {selected_city} | Live US AQI: {aqi} | PM2.5: {pm25} µg/m³ | Humidity: {hum}% | Wind: {wind} km/h
- User Profile: {health_status} | Home Setup: {indoor_setup} | Commute: {commute_mode} ({commute_km} km)
- Safest Outdoor Window: 12:00 PM - 4:00 PM

Reference WHO/CPCB/MoHFW Excerpts:
{q_context[:1500]}

User Question: {user_q}
Answer directly in 3-5 crisp bullet points or a short paragraph, referencing the live PM2.5/AQI numbers and safe window where relevant. Match the user's language (English or Romanized Hindi).
"""
                try:
                    ans = client.models.generate_content(
                        model="gemini-3.8-flash",
                        contents=chat_prompt,
                    ).text
                    st.markdown(ans)
                    st.session_state.chat_history.append({"role": "assistant", "content": ans})
                except Exception as e:
                    st.error(f"Chat Error: {e}")