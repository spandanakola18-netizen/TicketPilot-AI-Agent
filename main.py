import json
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file!")

client = genai.Client(api_key=api_key)

MODEL_ID = "gemini-3.5-flash-lite"

ORDERS_DB = {
    "A123": {"order_id": "A123", "status": "shipped", "carrier": "BlueDart", "eta": "2026-12-11"},
    "B456": {"order_id": "B456", "status": "processing", "carrier": None, "eta": "2026-12-13"},
    "C789": {"order_id": "C789", "status": "delivered", "carrier": "Delhivery", "eta": "Delivered on 2026-12-05"},
    "D012": {"order_id": "D012", "status": "cancelled", "carrier": None, "eta": None},
    "E345": {"order_id": "E345", "status": "out_for_delivery", "carrier": "DTDC", "eta": "Today"},
}

CUSTOMERS_DB = {
    "priya@example.com": {"name": "Priya", "order_id": "A123"},
    "rahul@example.com": {"name": "Rahul", "order_id": "E345"},
}


def lookup_order_status(order_id: str) -> dict:
    """Look up the current shipping status of an order by its ID."""
    order = ORDERS_DB.get(order_id.strip().upper())
    if not order:
        return {"order_id": order_id, "status": "not found"}
    return order


def lookup_customer(email: str) -> dict:
    """Look up a customer's name and recent order ID using their email address."""
    customer = CUSTOMERS_DB.get(email.strip().lower())
    if not customer:
        return {"email": email, "status": "customer not found"}
    return customer


TOOL_REGISTRY = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
}


def generate_with_retry(contents, config, model: str = MODEL_ID):
    for attempt in range(4):
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except errors.ServerError as exc:
            if exc.code != 503 or attempt == 3:
                raise
            wait = 2 ** attempt
            print(f"503 UNAVAILABLE. Retrying in {wait}s...")
            time.sleep(wait)


def run_tool_agent(user_prompt: str):
    config = types.GenerateContentConfig(
        tools=[lookup_order_status, lookup_customer],
        temperature=0,
    )
    contents = [user_prompt]

    for step in range(5):
        response = generate_with_retry(contents, config)
        print(f"\n--- RAW RESPONSE (STEP {step + 1}) ---")
        print(response.model_dump_json(indent=2))

        function_calls = response.function_calls or []
        if not function_calls:
            return response.text or "(No final text response)"

        if response.candidates and response.candidates[0].content:
            contents.append(response.candidates[0].content)

        tool_parts = []
        for call in function_calls:
            name = call.name
            args = dict(call.args or {})
            print(f"\nCalling Python Function: {name}({args})")

            result = TOOL_REGISTRY[name](**args) if name in TOOL_REGISTRY else {"error": "Unknown tool"}
            print(f"Tool Result: {json.dumps(result)}")

            tool_parts.append(
                types.Part.from_function_response(
                    name=name,
                    response={"result": result},
                )
            )

        contents.append(types.Content(role="user", parts=tool_parts))

    return "Stopped after max steps."


if __name__ == "__main__":
    queries = [
        "What's the status of order A123?",
        "Can you check order Z999 for me?",
        "What is the order status for priya@example.com?",
    ]
    for q in queries:
        print("=" * 60)
        print(f"USER: {q}")
        final_answer = run_tool_agent(q)
        print(f"\nFINAL ANSWER: {final_answer}\n")