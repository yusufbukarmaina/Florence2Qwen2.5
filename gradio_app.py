import os
import re
import gradio as gr
import torch
from huggingface_hub import HfApi
from transformers import AutoProcessor, AutoTokenizer, AutoModelForCausalLM, AutoModelForVision2Seq
from beaker_config import DATASET_ID, QWEN_MODEL_ID, FLORENCE_MODEL_ID, QUESTION_PROMPT

VOL_RE = re.compile(r"(-?\d+(?:\.\d+)?)")

def extract_number(text: str):
    if not text:
        return None
    m = VOL_RE.search(text)
    if not m:
        return None
    try:
        return float(m.group(1))
    except:
        return None

class Predictor:
    def __init__(self):
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.loaded_name = None

    def load(self, model_id: str):
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=True)
        except:
            if hasattr(self.processor, "tokenizer"):
                self.tokenizer = self.processor.tokenizer

        kwargs = dict(
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        try:
            self.model = AutoModelForVision2Seq.from_pretrained(model_id, **kwargs)
        except:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

        self.model.eval()
        self.loaded_name = model_id
        return f"✅ Loaded: {model_id}"

    @torch.no_grad()
    def predict(self, image):
        if self.model is None:
            return "❌ Load a model first.", None

        inputs = self.processor(images=image, text=QUESTION_PROMPT, return_tensors="pt")
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        out = self.model.generate(**inputs, max_new_tokens=16)
        text = self.tokenizer.decode(out[0], skip_special_tokens=True)
        vol = extract_number(text)
        return text, vol

P = Predictor()

def refresh_my_models():
    """
    Lists models under your HF account (requires HF token in env HF_TOKEN or huggingface-cli login).
    """
    api = HfApi()
    user = api.whoami()["name"]
    models = api.list_models(author=user)
    # return a short list of repo ids
    repo_ids = sorted(list({m.modelId for m in models}))
    return gr.Dropdown(choices=repo_ids, value=repo_ids[0] if repo_ids else None)

with gr.Blocks(title="Beaker Volume Predictor (Qwen2.5-VL / Florence-2)") as demo:
    gr.Markdown("# 🧪 Beaker Liquid Volume Prediction (mL)\nFine-tuned VLMs with LoRA")

    with gr.Row():
        dataset_box = gr.Textbox(
            label="Hugging Face Dataset (read-only)",
            value=DATASET_ID,
            interactive=False
        )

    with gr.Row():
        base_model_family = gr.Radio(
            choices=["qwen", "florence"],
            value="qwen",
            label="Model Family"
        )

    with gr.Row():
        model_source = gr.Radio(
            choices=["Base (pretrained)", "My HF model repo", "Local folder"],
            value="Base (pretrained)",
            label="Load model from"
        )

    with gr.Row():
        my_models_dd = gr.Dropdown(label="My HF model repos (click Refresh)", choices=[], interactive=True)
        refresh_btn = gr.Button("🔄 Refresh my HF repos")
        local_path = gr.Textbox(label="Local folder path (if using Local folder)", placeholder="./outputs/qwen_beaker_lora")

    status = gr.Textbox(label="Status", value="Not loaded", interactive=False)

    load_btn = gr.Button("✅ Load Selected Model")

    def choose_model_to_load(fam, source, my_repo, local_folder):
        if source == "Base (pretrained)":
            return QWEN_MODEL_ID if fam == "qwen" else FLORENCE_MODEL_ID
        if source == "My HF model repo":
            if not my_repo:
                raise gr.Error("No repo selected. Click Refresh and choose one.")
            return my_repo
        # Local folder
        if not local_folder:
            raise gr.Error("Provide a local folder path.")
        return local_folder

    def load_click(fam, source, my_repo, local_folder):
        model_id = choose_model_to_load(fam, source, my_repo, local_folder)
        msg = P.load(model_id)
        return msg

    refresh_btn.click(fn=refresh_my_models, inputs=[], outputs=[my_models_dd])
    load_btn.click(fn=load_click, inputs=[base_model_family, model_source, my_models_dd, local_path], outputs=[status])

    gr.Markdown("## 📷 Predict from an uploaded beaker image")
    with gr.Row():
        img = gr.Image(type="pil", label="Upload Beaker Image")
    with gr.Row():
        btn = gr.Button("🔍 Predict Volume")
    with gr.Row():
        raw_text = gr.Textbox(label="Model Output (raw text)")
        pred = gr.Number(label="Predicted Volume (mL)")

    btn.click(fn=P.predict, inputs=[img], outputs=[raw_text, pred])

demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
