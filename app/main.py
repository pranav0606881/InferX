from fastapi import FastAPI

from .schemas import GenerateRequest, GenerateResponse

app = FastAPI(title="InferX")


@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest) -> GenerateResponse:
    return GenerateResponse(text=request.prompt)
