from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import json

app = FastAPI()

@app.post("/observe")
async def observe(raw: dict):
    # Extract rays from numbered fields
    rays = []
    i = 0
    while f"ray_{i}" in raw:
        rays.append(raw[f"ray_{i}"])
        i += 1

    dist = raw.get("dist", 1.0)
    dirX = raw.get("dirX", 0.0)
    dirY = raw.get("dirY", 0.0)
    speed = raw.get("speed", 0.0)

    # Hardcoded action for now — just walk forward to test connection
    return {
        "forward": 1.0,
        "right": 0.0
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)