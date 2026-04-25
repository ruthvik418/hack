from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

r = client.post("/reset_v2", json={"task_id": "net_zero_profit", "seed": 500, "use_v2": True})
print("reset_v2:", r.json()["total_steps"])

r = client.get("/tasks_v2")
print("tasks_v2:", list(r.json().keys()))