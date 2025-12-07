# Install dependencies
#pip install -q langgraph langchain-groq unit-converter groq requests


# ----------------------------------------------------
#                      IMPORTS
# ----------------------------------------------------
from langgraph.graph import StateGraph
from typing import TypedDict
from langchain_groq import ChatGroq
from langchain.tools import tool
import datetime
import os
import re
import requests
from unit_converter.converter import convert


# ----------------------------------------------------
#                API KEY SETUP
# ----------------------------------------------------
os.environ["GROQ_API_KEY"] = "XXXXXXXXXXXXXXXXXX"
OPENWEATHER_KEY = "XXXXXXXXXXXXXXXXXX"


# ----------------------------------------------------
#                     STATE
# ----------------------------------------------------
class AgentState(TypedDict):
    question: str
    answer: str
    pending_weather: bool


# ----------------------------------------------------
#                    TOOLS
# ----------------------------------------------------

@tool
def calculator(expression: str) -> float:
    """Safely evaluate a math expression."""
    try:
        return eval(expression, {"__builtins__": {}}, {})
    except:
        return "Error: Invalid math expression."


@tool
def calendar_info(query: str) -> str:
    """Return today's date."""
    if query.lower() == "today":
        return str(datetime.date.today())
    return "Unknown calendar query."


@tool
def unit_convert(query: str) -> str:
    """Convert units using format: convert 10 km to miles"""
    try:
        pattern = r"convert ([\d\.]+) (\w+) to (\w+)"
        m = re.search(pattern, query.lower())

        if not m:
            return "Use format: convert 10 km to miles"

        value = float(m.group(1))
        from_u = m.group(2)
        to_u = m.group(3)

        result = convert(value, from_u, to_u)
        return f"{value} {from_u} = {result} {to_u}"
    except Exception:
        return "Invalid unit conversion."


# ----------------------------------------------------
#               REAL WEATHER TOOL
# ----------------------------------------------------
@tool
def weather_info(location: str) -> str:
    """Real weather using OpenWeatherMap API."""
    if not location or location.strip() == "":
        return "Please tell me the location.\nEnter the location: "

    url = f"https://api.openweathermap.org/data/2.5/weather?q={location}&appid={OPENWEATHER_KEY}&units=metric"
    response = requests.get(url)

    if response.status_code != 200:
        return f"Could not find weather for '{location}'. Try another city."

    data = response.json()

    temp = data["main"]["temp"]
    cond = data["weather"][0]["description"].title()

    return f"Weather in {location.title()}: {cond}, {temp}°C"


# ----------------------------------------------------
#                   LLM CLIENT
# ----------------------------------------------------
llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.environ["GROQ_API_KEY"])


# ----------------------------------------------------
#                ROUTER CLASSIFIER
# ----------------------------------------------------
def llm_router_classifier(question: str) -> str:
    prompt = f"""
Classify the user's question:

- CALC → math
- DATE → today's date
- UNIT → unit conversion
- WEATHER → weather queries
- LLM → general

Return one word only.

Question: "{question}"
Answer:
"""
    response = llm.invoke(prompt)
    return response.content.strip().upper()


# ----------------------------------------------------
#                ROUTER NODE
# ----------------------------------------------------
def router_node(state: AgentState) -> AgentState:

    if state.get("pending_weather", False):
        state["answer"] = "WEATHER"
        return state

    category = llm_router_classifier(state["question"])

    if category not in ["CALC", "DATE", "UNIT", "WEATHER", "LLM"]:
        category = "LLM"

    state["answer"] = category
    return state


# ----------------------------------------------------
#              TOOL EXECUTION NODES
# ----------------------------------------------------
def calc_node(state: AgentState) -> AgentState:
    q = state["question"]
    q = (q.replace("plus", "+")
           .replace("minus", "-")
           .replace("times", "*")
           .replace("divide", "/"))

    expression = re.sub(r"[^0-9+\-*/.]", " ", q)
    expression = " ".join(expression.split())

    result = calculator.run({"expression": expression})
    state["answer"] = f"The answer is: {result}"
    return state


def date_node(state: AgentState) -> AgentState:
    today = calendar_info.run({"query": "today"})
    state["answer"] = f"Today is: {today}"
    return state


def unit_node(state: AgentState) -> AgentState:
    result = unit_convert.run({"query": state["question"]})
    state["answer"] = result
    return state


# ----------------------------------------------------
#              WEATHER NODE (UPDATED)
# ----------------------------------------------------
def weather_node(state: AgentState) -> AgentState:

    # If waiting for location
    if state["pending_weather"]:
        result = weather_info.run({"location": state["question"]})
        state["pending_weather"] = False
        state["answer"] = result
        return state

    # See if user gave location in question
    match = re.search(r"in ([a-zA-Z\s]+)", state["question"].lower())
    if match:
        location = match.group(1).strip()
        state["answer"] = weather_info.run({"location": location})
        return state

    # Ask for location
    state["pending_weather"] = True
    state["answer"] = "Please tell me the location.\nEnter the location: "
    return state


def llm_node(state: AgentState) -> AgentState:
    response = llm.invoke(state["question"])
    state["answer"] = response.content
    return state


# ----------------------------------------------------
#                   GRAPH SETUP
# ----------------------------------------------------
graph = StateGraph(AgentState)

graph.add_node("router", router_node)
graph.add_node("calc", calc_node)
graph.add_node("date", date_node)
graph.add_node("unit", unit_node)
graph.add_node("weather", weather_node)
graph.add_node("llm", llm_node)

graph.set_entry_point("router")

graph.add_conditional_edges(
    "router",
    lambda state: state["answer"],
    {
        "CALC": "calc",
        "DATE": "date",
        "UNIT": "unit",
        "WEATHER": "weather",
        "LLM": "llm",
    }
)

graph.set_finish_point("calc")
graph.set_finish_point("date")
graph.set_finish_point("unit")
graph.set_finish_point("weather")
graph.set_finish_point("llm")

app = graph.compile()


# ----------------------------------------------------
#          FINAL CORRECTED RUNTIME LOOP
# ----------------------------------------------------
state = {"question": "", "answer": "", "pending_weather": False}

while True:
    user_question = input("\nAsk something (or type 'exit' to stop): ")

    if user_question.lower() == "exit":
        print("Goodbye! 👋")
        break

    state["question"] = user_question
    state = app.invoke(state)

    # If weather needs location → pause & ask immediately
    if state["pending_weather"]:
        print("ANSWER:", state["answer"])
        location = input("Enter the location: ")

        state["question"] = location
        state = app.invoke(state)

        print("ANSWER:", state["answer"])
        continue

    print("ANSWER:", state["answer"])
