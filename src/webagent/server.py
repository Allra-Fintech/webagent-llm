"""Single-request-at-a-time local Transformers inference server."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer


def serve(model_id, adapter=None, port=8080, quantize=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if adapter:
        from peft import PeftConfig
        adapter_config = PeftConfig.from_pretrained(adapter)
        model_id = adapter_config.base_model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(adapter or model_id)
    kwargs = {"device_map": "auto", "torch_dtype": "auto"}
    if quantize:
        if not torch.cuda.is_available():
            raise RuntimeError("4-bit serving requires CUDA; use an external local server for Apple Silicon")
        # Same NF4 setup the adapter was trained against.
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    if adapter:
        kwargs["revision"] = adapter_config.revision
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1024*1024:
                    raise ValueError("Invalid request size")
                request = json.loads(self.rfile.read(size))
                text = tokenizer.apply_chat_template(request["messages"], tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(text, return_tensors="pt").to(model.device)
                if inputs["input_ids"].shape[1] > 16384:
                    raise ValueError("Prompt exceeds server limit")
                with torch.inference_mode():
                    output = model.generate(**inputs, do_sample=False,
                        max_new_tokens=min(int(request.get("max_tokens", 1024)), 4096),
                        pad_token_id=tokenizer.eos_token_id)
                content = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                body = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:
                self.send_error(400, str(exc))

    print(f"Serving {model_id} on http://127.0.0.1:{port}", flush=True)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
