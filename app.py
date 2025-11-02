import re
import numpy as np
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModel

st.set_page_config(page_title="SAVIS-style Attention Explorer", layout="wide")

@st.cache_resource
def load_model(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_attentions=True)
    model.eval()
    return tokenizer, model

def sentence_split(text):
    # Lightweight sentence splitter (period, question, exclamation). Keeps delimiters.
    pieces = re.split(r'(?<=[.!?])\s+', text.strip())
    # Remove empty pieces and trim
    return [p.strip() for p in pieces if p.strip()]

def token_bounds_for_sentences(tokens, sentences):
    # Greedy alignment by string search on decoded tokens.
    # Simpler approach: re-tokenize sentences and accumulate lengths.
    # We will map each sentence to a span in input_ids by tokenizing sentence-wise and accumulating.
    return None

def get_sentence_boundaries(tokenizer, sentences):
    # Tokenize each sentence with special tokens off to build spans
    sent_token_ids = []
    for s in sentences:
        ids = tokenizer.encode(s, add_special_tokens=False)
        sent_token_ids.append(ids)
    # Build a flat list, then compute cumulative lengths
    lengths = [len(ids) for ids in sent_token_ids]
    boundaries = []
    start = 0
    for L in lengths:
        end = start + L
        boundaries.append((start, end))
        start = end
    return boundaries, sent_token_ids

def compute_attentions(tokenizer, model, text, max_tokens=480):
    # Tokenize full text (without truncation, but we cap for demo)
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"]
    if input_ids.shape[1] > max_tokens:
        input_ids = input_ids[:, :max_tokens]
    with torch.no_grad():
        outputs = model(input_ids, output_attentions=True)
    attentions = outputs.attentions  # tuple of (layers) each (batch, heads, seq, seq)
    return input_ids[0], attentions

def aggregate_across_layers(attentions):
    # attentions: tuple[L] of tensors (1, H, S, S)
    # Take elementwise max across layers
    stacked = torch.stack(attentions, dim=0)  # (L, 1, H, S, S)
    max_over_layers = torch.amax(stacked, dim=0)  # (1, H, S, S)
    return max_over_layers[0]  # (H, S, S)

def isa_matrix_from_token_attention(max_layer_attn, sentence_bounds):
    # max_layer_attn: (H, S, S)
    H, S, _ = max_layer_attn.shape
    m = len(sentence_bounds)
    isa = np.zeros((m, m), dtype=np.float32)
    # For each sentence pair, take max over token pairs and heads
    for i, (si, ei) in enumerate(sentence_bounds):
        for j, (sj, ej) in enumerate(sentence_bounds):
            # Slice token submatrices per head and take max
            # max over heads -> preserve strongest specialized signal
            sub = max_layer_attn[:, si:ei, sj:ej]  # (H, len_i, len_j)
            if sub.numel() == 0:
                val = 0.0
            else:
                val = torch.amax(sub).item()
            isa[i, j] = val
    # Normalize to [0,1] by global max (avoid div by 0)
    gmax = isa.max() if isa.size else 1.0
    if gmax > 0:
        isa = isa / gmax
    return isa

def token_heatmap_for_pair(max_layer_attn, bounds, i, j):
    (si, ei), (sj, ej) = bounds[i], bounds[j]
    sub = max_layer_attn[:, si:ei, sj:ej]  # (H, len_i, len_j)
    # Max over heads for visualization
    sub_max_heads = torch.amax(sub, dim=0) if sub.numel() > 0 else torch.zeros((0,0))
    return sub_max_heads.cpu().numpy()

st.title("🔎 SAVIS‑style Attention Explorer (Sentence‑Level)")
st.write("A lightweight demo that aggregates **token‑level attention** to **inter‑sentence attention (ISA)** using the *max* operator across layers and heads, inspired by SAVIS.")

default_text = """\
Q: The cafeteria had 23 apples. If they used 20 to make lunch and bought 6 more, how many apples do they have?
A: Let's think step by step. They started with 23. Using 20 leaves 3. Buying 6 gives 9. The answer is 9.

Q: Roger has 5 tennis balls. He buys 2 more cans of tennis balls. Each can has 3 tennis balls. How many tennis balls does he have now?
A: He starts with 5, two cans contain 6, total is 11. The answer is 11.

Q: Sammy wanted to go to where the people were. Where might he go?
A: People are often in populated areas. The answer is populated areas.
"""

st.sidebar.header("⚙️ Settings")
model_name = st.sidebar.selectbox(
    "Hugging Face model",
    [
        "distilbert-base-uncased",
        "bert-base-uncased",
    ],
    index=0
)

max_tokens = st.sidebar.slider("Max tokens", min_value=128, max_value=768, value=480, step=32)
text = st.text_area("Paste your text (include reasoning steps to see chains):", value=default_text, height=220)

tokenizer, model = load_model(model_name)
sentences = sentence_split(text)
if len(sentences) < 2:
    st.warning("Please provide at least two sentences.")
    st.stop()

# Build sentence boundary spans in token space by tokenizing each sentence and concatenating
bounds, sent_token_ids = get_sentence_boundaries(tokenizer, sentences)
# Concatenate token ids to form the full sequence (no special tokens)
flat_ids = torch.tensor([tid for ids in sent_token_ids for tid in ids], dtype=torch.long).unsqueeze(0)

# Compute attentions with the full concatenated sequence
with torch.no_grad():
    outputs = model(flat_ids, output_attentions=True)
attentions = outputs.attentions  # tuple of length L
max_layer_attn = aggregate_across_layers(attentions)  # (H, S, S)

# ISA (sentence x sentence)
isa = isa_matrix_from_token_attention(max_layer_attn, bounds)

st.subheader("🧭 Inter‑Sentence Attention (ISA)")
st.caption("Color = normalized max attention between any token pair across all heads & layers for the two sentences.")
# Plot with matplotlib (Streamlit native)
import matplotlib.pyplot as plt

fig1, ax1 = plt.subplots(figsize=(6, 6))
im = ax1.imshow(isa, aspect='auto')
ax1.set_xlabel("Sentence j")
ax1.set_ylabel("Sentence i")
ax1.set_title("ISA Heatmap")
plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
st.pyplot(fig1)

with st.expander("Show sentences"):
    for idx, s in enumerate(sentences):
        st.markdown(f"**{idx}**. {s}")

st.subheader("🔬 Token‑Level Focus Between Two Sentences")
col1, col2 = st.columns(2)
with col1:
    i_idx = st.number_input("Sentence i (row)", min_value=0, max_value=len(sentences)-1, value=0)
with col2:
    j_idx = st.number_input("Sentence j (column)", min_value=0, max_value=len(sentences)-1, value=1)

sub = token_heatmap_for_pair(max_layer_attn, bounds, i_idx, j_idx)

fig2, ax2 = plt.subplots(figsize=(6, 4))
if sub.size == 0:
    ax2.text(0.5, 0.5, "Empty selection (no tokens)", ha='center', va='center')
else:
    im2 = ax2.imshow(sub, aspect='auto')
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
ax2.set_xlabel(f"Tokens in sentence j = {j_idx}")
ax2.set_ylabel(f"Tokens in sentence i = {i_idx}")
ax2.set_title("Max-over-heads Token Attention")
st.pyplot(fig2)

st.markdown("---")
st.markdown("**How it works**: We take the element‑wise **max over layers**, then for each sentence pair we take the **max over token‑pairs** and **max over heads** — preserving strong specialized signals. This yields an ISA matrix (m×m) where *m* is the number of sentences.")
st.caption("Tip: Paste a Chain‑of‑Thought style answer to see stronger sequential ISA along reasoning steps.")