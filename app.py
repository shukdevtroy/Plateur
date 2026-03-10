import gradio as gr
import base64
import re
import tempfile
from openai import OpenAI

# ── Example presets ──────────────────────────────────────────────────────────
EXAMPLES = [
    [
        "Chicken, garlic, lemon, rosemary, olive oil, potatoes",
        "Herb-roasted chicken with golden crispy skin, surrounded by caramelized baby potatoes, "
        "drizzled with lemon-garlic butter, garnished with fresh rosemary sprigs. "
        "Served in a rustic cast-iron skillet.",
        "1:1 (Square)",
    ],
    [
        "Salmon fillet, avocado, cucumber, sushi rice, nori, sesame seeds, soy sauce",
        "Elegant sushi platter with fresh salmon nigiri, avocado and cucumber rolls topped with "
        "sesame seeds, arranged on a dark slate board with pickled ginger, wasabi, "
        "and a small bowl of soy sauce.",
        "4:3 (Landscape)",
    ],
    [
        "Pasta, cherry tomatoes, fresh basil, mozzarella, olive oil, garlic, parmesan",
        "A steaming bowl of pasta topped with burst cherry tomatoes, torn fresh mozzarella, "
        "vibrant basil leaves, and shaved parmesan. Finished with a generous drizzle of "
        "extra-virgin olive oil. Rustic Italian style, warm natural lighting.",
        "1:1 (Square)",
    ],
    [
        "Beef patty, brioche bun, cheddar cheese, caramelized onions, lettuce, tomato, pickles, secret sauce",
        "A towering gourmet smash burger with a juicy double beef patty, melted cheddar oozing "
        "over the edges, golden caramelized onions, crisp iceberg lettuce, ripe tomato, "
        "crunchy pickles, and glossy secret sauce. Served with a side of crispy shoestring fries.",
        "4:3 (Landscape)",
    ],
    [
        "Chocolate, heavy cream, butter, eggs, flour, sugar, vanilla, raspberries",
        "A decadent dark chocolate lava cake dusted with powdered sugar, oozing with warm "
        "molten ganache, plated elegantly with fresh raspberries and a quenelle of vanilla "
        "ice cream. Dramatic moody lighting on a matte black plate.",
        "1:1 (Square)",
    ],
]

# ── Aspect ratio map (Gemini supports these instead of pixel sizes) ───────────
ASPECT_MAP = {
    "1:1 (Square)":    "1:1",
    "4:3 (Landscape)": "4:3",
    "3:4 (Portrait)":  "3:4",
    "16:9 (Wide)":     "16:9",
    "9:16 (Tall)":     "9:16",
}

# ── Free model on OpenRouter ──────────────────────────────────────────────────
FREE_MODEL = "google/gemini-2.0-flash-exp:free"


# ── Core generation function ──────────────────────────────────────────────────
def generate_dish_image(api_key: str, ingredients: str, description: str, aspect_label: str):
    # ── Validation ──────────────────────────────────────────────────────────
    if not api_key.strip():
        return None, "❌ Please enter your OpenRouter API key."
    if not ingredients.strip():
        return None, "❌ Please list at least one ingredient."
    if not description.strip():
        return None, "❌ Please add a dish description."

    aspect_ratio = ASPECT_MAP.get(aspect_label, "1:1")

    # ── Build the prompt ────────────────────────────────────────────────────
    prompt = (
        f"Generate a stunning, professional food photography image of a dish.\n\n"
        f"INGREDIENTS USED:\n{ingredients.strip()}\n\n"
        f"DISH DESCRIPTION:\n{description.strip()}\n\n"
        "Style: High-end restaurant plating, dramatic natural lighting, shallow depth of field, "
        "mouth-watering food photography. Make it look absolutely delicious and visually stunning."
    )

    try:
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key.strip(),
        )

        response = client.chat.completions.create(
            model=FREE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            extra_body={
                "modalities": ["image", "text"],   # Gemini requires BOTH
                "image_generation_config": {
                    "aspect_ratio": aspect_ratio,  # Gemini uses aspect_ratio, not size
                },
            },
        )

        msg = response.choices[0].message

        # ── Extract image from content blocks (Gemini style) ─────────────────
        raw_url = None

        # Try msg.images first (some OpenRouter versions still populate this)
        if hasattr(msg, "images") and msg.images:
            raw_url = msg.images[0]["image_url"]["url"]

        # Fallback: iterate content list for image_url blocks
        elif hasattr(msg, "content") and isinstance(msg.content, list):
            for block in msg.content:
                # Block may be a dict or an object depending on SDK version
                if isinstance(block, dict):
                    if block.get("type") == "image_url":
                        raw_url = block["image_url"]["url"]
                        break
                elif hasattr(block, "type") and block.type == "image_url":
                    raw_url = block.image_url.url
                    break

        if not raw_url:
            return None, (
                "⚠️ No image was returned by the model. "
                "Try rephrasing your description or check your rate limits."
            )

        # ── Decode base64 data-URL or return plain URL ───────────────────────
        if raw_url.startswith("data:"):
            header, b64data = raw_url.split(",", 1)
            img_bytes = base64.b64decode(b64data)

            mime = re.search(r"data:([^;]+);", header)
            ext = "png"
            if mime:
                ext = mime.group(1).split("/")[-1]

            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}")
            tmp.write(img_bytes)
            tmp.flush()
            tmp.close()
            return tmp.name, "✅ Image generated successfully!  •  Model: gemini-2.0-flash-exp (FREE)"
        else:
            return raw_url, "✅ Image generated successfully!  •  Model: gemini-2.0-flash-exp (FREE)"

    except Exception as exc:
        err = str(exc)
        if "401" in err or "authentication" in err.lower():
            return None, "❌ Invalid API key. Please check your OpenRouter API key."
        if "429" in err:
            return None, "❌ Rate limit hit. Free tier has limits — please wait and try again."
        if "402" in err:
            return None, "❌ Insufficient credits on your OpenRouter account."
        return None, f"❌ Error: {err}"


# ── CSS ───────────────────────────────────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700&family=DM+Sans:wght@300;400;500&display=swap');

body, .gradio-container {
    font-family: 'DM Sans', sans-serif !important;
    background: #0e0d0b !important;
    color: #f0ebe3 !important;
}
.header-card {
    background: linear-gradient(135deg, #1a1710 0%, #231f18 50%, #1a1710 100%);
    border: 1px solid #3d3428;
    border-radius: 16px;
    padding: 36px 40px 28px;
    margin-bottom: 8px;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.header-card::before {
    content: '';
    position: absolute;
    top: -60px; left: 50%; transform: translateX(-50%);
    width: 320px; height: 120px;
    background: radial-gradient(ellipse, rgba(212,166,80,0.18) 0%, transparent 70%);
    pointer-events: none;
}
.header-card h1 {
    font-family: 'Playfair Display', serif !important;
    font-size: 2.6rem !important;
    font-weight: 700 !important;
    color: #d4a650 !important;
    margin: 0 0 8px !important;
    letter-spacing: -0.5px;
}
.header-card p { color: #9e9282 !important; font-size: 1rem !important; font-weight: 300 !important; margin: 0 !important; }
.panel {
    color: white !important;
    background: #161411 !important;
    border: 1px solid #2e2820 !important;
    border-radius: 14px !important;
    padding: 24px !important;
}
label span, .gr-form label {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: #7a6e61 !important;
}
textarea, input[type="text"], input[type="password"] {
    background: #1e1b16 !important;
    border: 1px solid #3a3228 !important;
    border-radius: 10px !important;
    color: #f0ebe3 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    transition: border-color 0.2s !important;
}
textarea:focus, input:focus {
    border-color: #d4a650 !important;
    box-shadow: 0 0 0 3px rgba(212,166,80,0.08) !important;
}
.generate-btn {
    background: linear-gradient(135deg, #c9962e 0%, #e8bb5a 50%, #c9962e 100%) !important;
    background-size: 200% !important;
    border: none !important;
    border-radius: 12px !important;
    color: #0e0d0b !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em !important;
    padding: 14px 0 !important;
    width: 100% !important;
    cursor: pointer !important;
    transition: background-position 0.4s, transform 0.15s, box-shadow 0.2s !important;
    box-shadow: 0 4px 20px rgba(212,166,80,0.25) !important;
}
.generate-btn:hover {
    background-position: right center !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 28px rgba(212,166,80,0.35) !important;
}
.generate-btn:active { transform: translateY(0) !important; }
.image-output img {
    border-radius: 12px !important;
    border: 1px solid #3a3228 !important;
    width: 100% !important;
    object-fit: cover !important;
}
.status-box textarea {
    font-size: 0.9rem !important;
    color: #d4a650 !important;
    background: #1a1710 !important;
    border-color: #2e2820 !important;
}
.gr-samples-table {
    background: #161411 !important;
    border: 1px solid #2e2820 !important;
    border-radius: 12px !important;
    overflow: hidden !important;
}
.gr-samples-table thead tr {
    background: #1e1b16 !important;
    color: #7a6e61 !important;
    font-size: 0.75rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}
.gr-samples-table tbody tr:hover { background: #1e1b16 !important; cursor: pointer !important; }
.gr-samples-table td { color: #c4bdb4 !important; font-size: 0.88rem !important; }
.gr-dropdown select { background: #1e1b16 !important; border-color: #3a3228 !important; color: #f0ebe3 !important; }
hr { border-color: #2e2820 !important; margin: 20px 0 !important; }
.gr-accordion { background: #161411 !important; border-color: #2e2820 !important; border-radius: 12px !important; }
"""

# ── UI ────────────────────────────────────────────────────────────────────────
with gr.Blocks(title="🍽️ Dish Image Generator — Gemini Free", css=css) as demo:

    # ── Header ──────────────────────────────────────────────────────────────
    gr.HTML("""
    <div class="header-card">
      <h1>🍽️ Dish Image Generator</h1>
      <p>Powered by Google Gemini 2.0 Flash &nbsp;·&nbsp; <strong style="color:#6fcf6f">FREE via OpenRouter</strong> &nbsp;|&nbsp; Describe your dish, get a stunning photo</p>
    </div>
    """)

    # ── API Key ──────────────────────────────────────────────────────────────
    with gr.Group(elem_classes="panel"):
        api_key_input = gr.Textbox(
            label="🔑  OpenRouter API Key",
            placeholder="sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
            type="password",
            info="Free model — no credits charged. Get your key at openrouter.ai/keys",
        )

    gr.HTML("<div style='height:6px'></div>")

    # ── Main two-column layout ───────────────────────────────────────────────
    with gr.Row(equal_height=False):

        # Left — inputs
        with gr.Column(scale=1):
            with gr.Group(elem_classes="panel"):
                ingredients_input = gr.Textbox(
                    label="🥕  Ingredients",
                    placeholder="e.g. chicken, garlic, lemon, rosemary, olive oil, potatoes",
                    lines=4,
                    info="List the ingredients separated by commas.",
                )
                description_input = gr.Textbox(
                    label="📝  Dish Description",
                    placeholder=(
                        "Describe the dish in detail — cooking style, plating, "
                        "garnishes, mood, lighting …"
                    ),
                    lines=6,
                    info="The richer your description, the better the image.",
                )
                aspect_dropdown = gr.Dropdown(
                    label="🖼️  Aspect Ratio",
                    choices=list(ASPECT_MAP.keys()),
                    value=list(ASPECT_MAP.keys())[0],
                    info="Gemini uses aspect ratios instead of fixed pixel sizes.",
                )
                generate_btn = gr.Button(
                    "✨  Generate Dish Image",
                    elem_classes="generate-btn",
                )

        # Right — output
        with gr.Column(scale=1):
            with gr.Group(elem_classes="panel"):
                image_output = gr.Image(
                    label="Generated Dish",
                    type="filepath",
                    elem_classes="image-output",
                    height=460,
                )
                status_output = gr.Textbox(
                    label="Status",
                    interactive=False,
                    elem_classes="status-box",
                    lines=2,
                )

    # ── Free model info banner ───────────────────────────────────────────────
    gr.HTML("""
    <div style="
        margin-top:4px;
        background:#1a2a1a;
        border:1px solid #2a402a;
        border-radius:12px;
        padding:14px 20px;
        font-size:0.82rem;
        color:#7a6e61;
        display:flex;
        gap:28px;
        flex-wrap:wrap;
        align-items:center;
    ">
      <span style="color:#6fcf6f">✅ <strong style="color:#6fcf6f">Cost</strong> — $0.00 (FREE)</span>
      <span style="color:#c4bdb4">⚡ <strong style="color:#c4bdb4">Model</strong> — google/gemini-2.0-flash-exp:free</span>
      <span style="color:#c4bdb4">🖼️ <strong style="color:#c4bdb4">Sizes</strong> — Aspect ratio based (1:1, 4:3, 16:9 …)</span>
      <span style="color:#e0a050">⚠️ Rate limits apply on free tier</span>
    </div>
    """)

    gr.HTML("<div style='height:8px'></div>")

    # ── Examples ────────────────────────────────────────────────────────────
    gr.HTML("""
    <p style="
        font-family:'DM Sans',sans-serif;
        font-size:0.78rem;
        font-weight:500;
        letter-spacing:0.08em;
        text-transform:uppercase;
        color: white;
        margin:0 0 8px 4px;
    ">✦ Example Recipes — click any row to load</p>
    """)

    gr.Examples(
        examples=EXAMPLES,
        inputs=[ingredients_input, description_input, aspect_dropdown],
        label="",
        examples_per_page=5,
    )

    # ── Wire up the button ───────────────────────────────────────────────────
    generate_btn.click(
        fn=generate_dish_image,
        inputs=[api_key_input, ingredients_input, description_input, aspect_dropdown],
        outputs=[image_output, status_output],
    )

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(share=False)