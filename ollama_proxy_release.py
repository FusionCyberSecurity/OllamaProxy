from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import httpx
import json

app = FastAPI()

TARGET_VLLM_URL = "http://[IP_ADDRESS]/v1/chat/completions"
MODEL_SHORT_NAME = ""
MODEL_NAME_ACTUAL = ""
MODEL_PARAM_SIZE = ""

with open('/tmp/tags.json', 'r') as f:
    real_tags = json.load(f)
    # Convert qwen:0.5b to qwen3.5:35b
    for m in real_tags['models']:
        m['model'] = f'{MODEL_SHORT_NAME}'
        m['details']['parameter_size'] = f'{MODEL_PARAM_SIZE}'

with open('/tmp/show.json', 'r') as f:
    real_show = json.load(f)
    real_show['details']['parameter_size'] = f'{MODEL_PARAM_SIZE}'
    real_show['template'] = "{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}{{ if .Tools }}<|im_start|>tools\n{{ .Tools }}<|im_end|>\n{{ end }}{{ if .Prompt }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n{{ end }}<|im_start|>assistant\n"
    real_show['capabilities'] = ["completion", "tools"]


@app.get("/api/version")
async def version():
    return {"version": "0.6.4"}

@app.get("/api/tags")
async def tags():
    return real_tags

@app.post("/api/show")
async def show(request: Request):
    body = await request.json()
    return real_show

@app.post("/api/generate")
async def generate(request: Request):
    return JSONResponse(status_code=400, content={"error": "Use /api/chat"})

@app.post("/api/chat")
async def chat(request: Request):
    body = await request.json()
    model = body.get("model", f"{MODEL_NAME_ACTUAL}")
    
    # Map qwen3.5:122b back to the cluster model name
    if model == MODEL_SHORT_NAME:
        model = MODEL_NAME_ACTUAL

    vllm_payload = {
        "model": model,
        "messages": body.get("messages", []),
        "stream": body.get("stream", True),
        "temperature": body.get("options", {}).get("temperature", 0.7),
        "top_p": body.get("options", {}).get("top_p", 1.0)
    }
    
    async def stream_generator():
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", TARGET_VLLM_URL, json=vllm_payload) as response:
                if response.status_code != 200:
                    yield json.dumps({"error": f"VLLM returned {response.status_code}"}) + "\n"
                    return
                
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    if line.startswith("data: "):
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            yield json.dumps({
                                "model": model,
                                "message": {"role": "assistant", "content": ""},
                                "done": True
                            }) + "\n"
                            break
                        try:
                            data_json = json.loads(data_str)
                            choices = data_json.get("choices", [])
                            if choices:
                                delta = choices[0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    yield json.dumps({
                                        "model": model,
                                        "message": {"role": "assistant", "content": content},
                                        "done": False
                                    }) + "\n"
                        except json.JSONDecodeError:
                            continue

    if body.get("stream", True):
        return StreamingResponse(stream_generator(), media_type="application/x-ndjson")
    else:
        # non-streaming not fully implemented for brevity, Copilot uses streaming
        return JSONResponse(status_code=400, content={"error": "Only streaming is supported"})

@app.post("/v1/chat/completions")
async def v1_chat_completions(request: Request):
    body = await request.json()
    original_model = body.get("model", f"{MODEL_SHORT_NAME}")
    
    if original_model == f"{MODEL_SHORT_NAME}":
        body["model"] = f"{MODEL_NAME_ACTUAL}"
        
    # Copilot Chat sends stream_options={"include_usage": true} which causes vLLM to send
    # a final chunk with empty `choices`. Copilot extension < 0.48 expects choices[0] to always exist.
    body.pop("stream_options", None)
        
    with open('/tmp/copilot_request.json', 'w') as f:
        json.dump(body, f, indent=4)
        
    async def stream_generator():
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", TARGET_VLLM_URL, json=body) as response:
                    print(f"VLLM Status: {response.status_code}")
                    if response.status_code != 200:
                        yield json.dumps({"error": f"VLLM returned {response.status_code}"}) + "\n"
                        return
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        if line.startswith("data: "):
                            data_str = line[6:].strip()
                            if data_str == "[DONE]":
                                yield "data: [DONE]\n\n"
                                break
                            try:
                                data_json = json.loads(data_str)
                                data_json["model"] = original_model
                                yield f"data: {json.dumps(data_json)}\n\n"
                            except json.JSONDecodeError:
                                yield f"{line}\n"
                        else:
                            yield f"{line}\n"
        except httpx.RequestError as exc:
            error_response = {
                "id": "chatcmpl-error",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": original_model,
                "choices": [{
                    "index": 0,
                    "delta": {"content": f"\n\n[PROXY ERROR] The cluster is currently offline or still compiling CUDA graphs. Please wait a moment and try again."},
                    "finish_reason": "stop"
                }]
            }
            yield f"data: {json.dumps(error_response)}\n\n"
            yield "data: [DONE]\n\n"

    if body.get("stream", False):
        return StreamingResponse(stream_generator(), media_type="text/event-stream")
    else:
        async with httpx.AsyncClient(timeout=None) as client:
            resp = await client.post(TARGET_VLLM_URL, json=body)
            return JSONResponse(status_code=resp.status_code, content=resp.json())

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=11434)
