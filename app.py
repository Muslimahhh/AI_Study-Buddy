# app.py
# NeuroStudy Buddy - stable UI, meaningful controls, cross platform helpers, and a working Pomodoro.

import os
import re
import sys
import json
import time
import tempfile
import pathlib
import subprocess

import streamlit as st
import textstat
from dotenv import load_dotenv
from gtts import gTTS
from openai import OpenAI

# -------------------------
# Optional proxy cleanup (toggle with NSB_CLEAR_PROXIES=0 to keep proxies)
# -------------------------
if os.environ.get("NSB_CLEAR_PROXIES", "1") == "1":
    for var in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"]:
        os.environ.pop(var, None)

# -------------------------
# Environment and OpenAI client
# -------------------------
load_dotenv()
DEFAULT_MODEL = "gpt-4o-mini"


def get_openai_client() -> OpenAI:
    """
    Create an OpenAI client using an API key from environment or Streamlit secrets.
    This lets the app work locally with a .env file and on hosted platforms that use secrets.
    """
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets.get("OPENAI_API_KEY", None)  # type: ignore[attr-defined]
        except Exception:
            api_key = None

    if not api_key:
        st.error(
            "OpenAI API key is missing.\n\n"
            "Set OPENAI_API_KEY in a .env file or your environment variables, "
            "or add it to Streamlit secrets before running this app."
        )
        st.stop()

    return OpenAI(api_key=api_key)


client = get_openai_client()

# -------------------------
# Streamlit page config
# -------------------------
st.set_page_config(
    page_title="NeuroStudy Buddy",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------------
# Session state init
# -------------------------
def init_state() -> None:
    """
    Initialize default values in Streamlit session state.
    """
    ss = st.session_state

    # Core text and readability
    ss.setdefault("transformed_text", "")
    ss.setdefault("readability", {})
    ss.setdefault("last_output_meta", {})

    # Summary and quiz cache
    ss.setdefault("summary_text", "")
    ss.setdefault("summary_source_hash", "")
    ss.setdefault("quiz_text", "")
    ss.setdefault("quiz_source_hash", "")
    ss.setdefault("quiz_source_count", 0)

    # Pomodoro state
    ss.setdefault("pomodoro_mode", "Off")          # "Off", "25/5", "30/10"
    ss.setdefault("pomodoro_phase", "Focus")       # "Focus" or "Break"
    ss.setdefault("pomodoro_running", False)
    ss.setdefault("pomodoro_started_at", None)     # epoch seconds
    ss.setdefault("pomodoro_remaining", 0)         # seconds remaining in current phase

    # Attention tracker process handle
    ss.setdefault("tracker_proc", None)


init_state()

# -------------------------
# Cross platform tracker helpers
# -------------------------
def tracker_script_path() -> str:
    """
    Return the path to attention_tracker.py located next to this file.
    """
    here = pathlib.Path(__file__).resolve().parent
    script = here / "attention_tracker.py"
    return str(script)


def start_tracker() -> None:
    """
    Launch the attention tracker as a separate Python process.
    On Windows this hides the console window.
    """
    existing_proc = st.session_state.get("tracker_proc")
    if existing_proc is not None:
        try:
            existing_proc.terminate()
        except Exception:
            pass
        st.session_state.tracker_proc = None

    creationflags = 0
    if sys.platform.startswith("win"):
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    script = tracker_script_path()
    if not os.path.isfile(script):
        st.error("attention_tracker.py not found next to app.py.")
        return

    try:
        proc = subprocess.Popen([sys.executable, script], creationflags=creationflags)
        st.session_state.tracker_proc = proc
        st.success("Attention tracker launched.")
    except Exception as e:
        st.error(f"Failed to start tracker: {e}")


def stop_tracker() -> None:
    """
    Stop the attention tracker process if it is running.
    """
    proc = st.session_state.get("tracker_proc")
    if not proc:
        st.info("No tracker process to stop.")
        return

    try:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
        st.session_state.tracker_proc = None
        st.success("Attention tracker stopped.")
    except Exception as e:
        st.error(f"Could not stop tracker: {e}")

# -------------------------
# Utilities
# -------------------------
def strip_markdown(text: str) -> str:
    """
    Remove most Markdown formatting while keeping the raw text.
    Used for readability scoring and as a base for TTS cleaning.
    """
    # Remove images
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    # Replace links with their text
    text = re.sub(r"\[([^\]]+)\]\((.*?)\)", r"\1", text)
    # Remove headings
    text = re.sub(r"#{1,6}\s*", "", text)
    # Remove inline code
    text = re.sub(r"`{1,3}.*?`{1,3}", "", text)
    # Remove blockquotes
    text = re.sub(r"^\s*>\s?", "", text, flags=re.MULTILINE)
    # Remove emphasis markers
    text = re.sub(r"[*_~`]{1,3}", "", text)
    # Remove horizontal rules
    text = re.sub(r"^-+\s*$", "", text, flags=re.MULTILINE)
    # Collapse extra spaces
    text = re.sub(r"[^\S\r\n]+", " ", text)
    return text.strip()


def clean_text_for_tts(text: str) -> str:
    """
    Prepare text for text to speech.
    Keep letters, digits, whitespace, and a conservative set of punctuation and math symbols.
    """
    text = strip_markdown(text)
    text = re.sub(r"[^\w\s\.,;:!\?\(\)\[\]'\"\-+=/*%]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def render_markdown_block(md_text: str, font_px: int, dyslexia_mode: bool, focus_mode: bool) -> None:
    """
    Render markdown using a custom HTML block and the browser side 'marked' parser.
    This gives better control over font size and spacing than plain st.markdown.
    """
    import streamlit.components.v1 as components

    md_json = json.dumps(md_text)
    font_family = "OpenDyslexic, Arial, sans-serif" if dyslexia_mode else "Arial, sans-serif"
    background = "#FFF8E1" if focus_mode else "transparent"
    border_left = "5px solid #FFA000" if focus_mode else "none"
    padding = "16px" if focus_mode else "0"

    html_block = f"""
    <div id="nsb-container" style="
        font-family: {font_family};
        font-size: {font_px}px;
        line-height: 1.7;
        letter-spacing: {'1.1px' if dyslexia_mode else '0.2px'};
        background: {background};
        color: #222;
        padding: {padding};
        border-left: {border_left};
        border-radius: 8px;
    ">
      <div id="nsb-content"></div>
    </div>
    <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
    <script>
      const md = {md_json};
      const html = marked.parse(md, {{ breaks: true, gfm: true }});
      const container = document.getElementById("nsb-content");
      if (container) {{
        container.innerHTML = html;
      }}
    </script>
    """
    components.html(html_block, height=450, scrolling=True)

# -------------------------
# Pomodoro helpers
# -------------------------
def phase_duration_seconds(mode: str, phase: str) -> int:
    """
    Return duration in seconds for the given Pomodoro mode and phase.
    """
    if mode == "25/5":
        return 25 * 60 if phase == "Focus" else 5 * 60
    if mode == "30/10":
        return 30 * 60 if phase == "Focus" else 10 * 60
    return 0


def ensure_remaining_initialized() -> None:
    """
    If remaining is zero but mode is active, set remaining to full phase length.
    If mode is Off, reset state.
    """
    if st.session_state.pomodoro_mode == "Off":
        st.session_state.pomodoro_remaining = 0
        st.session_state.pomodoro_started_at = None
        st.session_state.pomodoro_running = False
        return
    if st.session_state.pomodoro_remaining <= 0:
        st.session_state.pomodoro_remaining = phase_duration_seconds(
            st.session_state.pomodoro_mode, st.session_state.pomodoro_phase
        )


def pomodoro_start() -> None:
    """
    Start the Pomodoro timer for the current phase.
    """
    if st.session_state.pomodoro_mode == "Off":
        return
    ensure_remaining_initialized()
    st.session_state.pomodoro_started_at = time.time()
    st.session_state.pomodoro_running = True


def pomodoro_pause() -> None:
    """
    Pause the Pomodoro timer and store remaining time.
    """
    if st.session_state.pomodoro_running and st.session_state.pomodoro_started_at:
        elapsed = int(time.time() - st.session_state.pomodoro_started_at)
        st.session_state.pomodoro_remaining = max(
            0, st.session_state.pomodoro_remaining - elapsed
        )
    st.session_state.pomodoro_running = False
    st.session_state.pomodoro_started_at = None


def pomodoro_reset() -> None:
    """
    Reset the Pomodoro timer to the initial Focus phase.
    """
    st.session_state.pomodoro_running = False
    st.session_state.pomodoro_phase = "Focus"
    st.session_state.pomodoro_started_at = None
    st.session_state.pomodoro_remaining = 0


def pomodoro_tick_and_render() -> None:
    """
    Update remaining time, switch phases when needed, and render the Pomodoro panel.
    Uses a gentle auto refresh while running.
    """
    if st.session_state.pomodoro_mode == "Off":
        return

    st.markdown("### ⏱ Pomodoro")

    ensure_remaining_initialized()

    if st.session_state.pomodoro_running and st.session_state.pomodoro_started_at:
        elapsed = int(time.time() - st.session_state.pomodoro_started_at)
        remaining = max(0, st.session_state.pomodoro_remaining - elapsed)
    else:
        remaining = st.session_state.pomodoro_remaining

    if st.session_state.pomodoro_running and remaining == 0:
        st.session_state.pomodoro_phase = (
            "Break" if st.session_state.pomodoro_phase == "Focus" else "Focus"
        )
        st.session_state.pomodoro_remaining = phase_duration_seconds(
            st.session_state.pomodoro_mode, st.session_state.pomodoro_phase
        )
        st.session_state.pomodoro_started_at = time.time()
        remaining = st.session_state.pomodoro_remaining

    total_for_phase = phase_duration_seconds(
        st.session_state.pomodoro_mode, st.session_state.pomodoro_phase
    )
    if (
        st.session_state.pomodoro_running
        and st.session_state.pomodoro_remaining < total_for_phase
    ):
        total_for_phase = st.session_state.pomodoro_remaining

    mins = remaining // 60
    secs = remaining % 60
    st.write(f"Phase: **{st.session_state.pomodoro_phase}**")
    st.write(f"Remaining: **{mins:02d}:{secs:02d}**")
    progress = 0.0 if total_for_phase == 0 else 1.0 - (remaining / total_for_phase)
    st.progress(progress)

    if st.session_state.pomodoro_running:
        time.sleep(1)
        st.rerun()

# -------------------------
# Sidebar controls
# -------------------------
with st.sidebar:
    st.title("🧠 Preferences")

    learning_style = st.radio("Learning style", ["Visual", "Verbal", "Hands-On"])
    simpl_level = st.slider(
        "Simplification level",
        min_value=1,
        max_value=5,
        value=3,
        help="1 is minimal changes. 5 is very simple with more scaffolding.",
    )
    dyslexia_mode = st.checkbox("Dyslexia friendly mode", value=False)
    focus_mode = st.checkbox("ADHD focus mode", value=False)
    font_size = st.slider("Font size for transformed text", 14, 24, 18)

    st.markdown("### Pomodoro")
    mode_options = ["Off", "25/5", "30/10"]
    current_index = mode_options.index(st.session_state.pomodoro_mode)
    new_mode = st.selectbox("Timer mode", mode_options, index=current_index)

    if new_mode != st.session_state.pomodoro_mode:
        st.session_state.pomodoro_mode = new_mode
        pomodoro_reset()

    pom_col1, pom_col2, pom_col3 = st.columns(3)
    with pom_col1:
        if st.button("Start"):
            pomodoro_start()
    with pom_col2:
        if st.button("Pause"):
            pomodoro_pause()
    with pom_col3:
        if st.button("Reset"):
            pomodoro_reset()

    st.markdown("### Attention tracker")
    enable_tracker = st.checkbox("Show tracker controls")
    if enable_tracker:
        st.caption(
            "The attention tracker opens a separate window using your camera. "
            "Remember to stop it before closing the app."
        )
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            if st.button("Start tracker"):
                start_tracker()
        with t_col2:
            if st.button("Stop tracker"):
                stop_tracker()

# -------------------------
# Header
# -------------------------
st.title("🧠 NeuroStudy Buddy")
st.subheader("Smart text transformer for attention and reading support")

# Simple inline Pomodoro preview
if st.session_state.pomodoro_mode != "Off":
    preview_remaining = st.session_state.pomodoro_remaining
    preview_mins = preview_remaining // 60 if preview_remaining else 0
    st.info(
        f"Pomodoro {st.session_state.pomodoro_phase.lower()} phase. "
        f"Approx {preview_mins} minutes in this block."
    )

# -------------------------
# Input area and controls
# -------------------------
user_input = st.text_area(
    "Enter text to transform:",
    height=250,
    placeholder="Paste lecture notes, textbook passages, or assignments here...",
)

col1, col2, col3 = st.columns(3)
with col1:
    output_format = st.selectbox(
        "Output style",
        ["Simplified", "Bullet Points", "Concept Map", "Step-by-Step", "Q&A"],
    )
with col2:
    add_quiz = st.checkbox("Generate practice quiz")
    quiz_count = st.slider(
        "Number of questions", 5, 7, 6, disabled=not add_quiz
    )
with col3:
    add_summary = st.checkbox("Include key points summary")

# -------------------------
# LLM prompt builders and calls
# -------------------------
def build_transform_instructions(
    learning_style: str, simpl_level: int, output_format: str
) -> str:
    """
    Build detailed instructions for the transformation call.
    Encodes simplification level, learning style, and output format as explicit rules.
    """
    chunk_count_map = {1: 3, 2: 4, 3: 5, 4: 6, 5: 7}
    sentence_target_map = {
        1: "up to 20 words",
        2: "up to 18 words",
        3: "up to 16 words",
        4: "up to 14 words",
        5: "up to 12 words",
    }
    vocab_map = {
        1: "standard academic wording",
        2: "slightly simpler wording",
        3: "plain wording with fewer rare terms",
        4: "basic wording with everyday terms",
        5: "very basic wording with concrete terms",
    }

    chunk_count = chunk_count_map[simpl_level]
    sentence_target = sentence_target_map[simpl_level]
    vocab = vocab_map[simpl_level]

    if learning_style == "Visual":
        style_guidance = (
            "Use visual language, spatial analogies, and depict structures. "
            "Avoid long chains of text without structure."
        )
    elif learning_style == "Verbal":
        style_guidance = (
            "Use storytelling and relatable examples. Keep a strong narrative thread "
            "and repeat key terms."
        )
    else:
        style_guidance = (
            "Provide concrete applications and mini activities. Tie each idea to an "
            "action or quick experiment."
        )

    if output_format == "Simplified":
        format_block = (
            f"Format strictly as {chunk_count} titled mini sections.\n"
            "Each section begins with 'Main Point:' and contains 1 to 2 short paragraphs.\n"
            f"Sentences are {sentence_target}.\n"
            f"Vocabulary is {vocab}.\n"
            "Include 2 to 3 key terms per section in **bold**."
        )
    elif output_format == "Bullet Points":
        format_block = (
            f"Format strictly as {chunk_count} bullet clusters.\n"
            "Each cluster has a short title line, then 3 to 5 bullets with short sentences "
            f"{sentence_target}.\n"
            "Use **bold** for key terms only. No paragraphs."
        )
    elif output_format == "Concept Map":
        format_block = (
            "Format strictly as a concept map outline.\n"
            "Provide:\n"
            "- Nodes: 8 to 12 items, each as 'Node: <name> - 1 short clause'\n"
            "- Edges: 8 to 15 items, each as 'Edge: <A> -> <B> because <reason>'\n"
            "No extra text outside 'Nodes' and 'Edges' lists."
        )
    elif output_format == "Step-by-Step":
        format_block = (
            f"Format strictly as {chunk_count} numbered steps.\n"
            "Each step has a short title and 1 to 2 lines of instruction with "
            f"{vocab} and sentences {sentence_target}.\n"
            "End with a quick check line 'You should be able to...'. No extra sections."
        )
    else:
        format_block = (
            f"Format strictly as {chunk_count} Q&A pairs.\n"
            "Each 'Q:' asks a key question in plain words.\n"
            f"Each 'A:' answers in 2 to 3 short sentences with {vocab}.\n"
            "No extra commentary."
        )

    support_block = (
        "Keep paragraphs small.\n"
        "Add one short reflection question after every second section to support attention.\n"
        "If a word is likely hard to pronounce, add a simple phonetic hint in parentheses once, "
        "for example dopamine (DOH-puh-meen)."
    )

    instructions = f"""
You are a specialist in neurodiverse education. Follow every rule exactly.

Learning style focus:
- {style_guidance}

Structure and simplicity:
- Use {vocab}.
- Limit sentences to {sentence_target}.
- Split content into clear chunks.

Output format:
- {format_block}

Support:
- {support_block}

Strictness:
- Do not add unrelated emojis.
- Do not include filler or apologies.
- Keep output self-contained, with no references to these rules.
""".strip()
    return instructions


def call_openai_transform(
    source_text: str, learning_style: str, simpl_level: int, output_format: str
) -> str:
    """
    Call the OpenAI model to transform the user's text according to the instructions.
    """
    instructions = build_transform_instructions(learning_style, simpl_level, output_format)
    resp = client.chat.completions.create(
        model=DEFAULT_MODEL,
        temperature=0.5,
        max_tokens=1400,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise writing and learning coach. "
                    "Always follow formatting rules exactly."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{instructions}\n\n"
                    f"Original text:\n{source_text}\n\n"
                    "Return the transformed version only."
                ),
            },
        ],
    )
    return resp.choices[0].message.content.strip()


def call_openai_summary(transformed_text: str) -> str:
    """
    Call the OpenAI model to generate a compact bullet point summary.
    """
    prompt = (
        "Summarize the key points in 5 to 7 bullets, plain wording, no fluff.\n"
        "Only bullets. 1 line each.\n\n"
        f"Text:\n{transformed_text}\n"
    )
    resp = client.chat.completions.create(
        model=DEFAULT_MODEL,
        temperature=0.2,
        max_tokens=300,
        messages=[
            {"role": "system", "content": "You create compact study summaries."},
            {"role": "user", "content": prompt},
        ],
    )
    return resp.choices[0].message.content.strip()


def call_openai_quiz(transformed_text: str, count: int) -> str:
    """
    Call the OpenAI model to generate a multiple choice quiz.
    """
    prompt = (
        f"Create {count} multiple-choice questions covering the most important ideas.\n"
        "Each question has 1 correct answer and 3 plausible distractors.\n"
        "Label choices A, B, C, D.\n"
        "After each question and its options, add a line 'Answer: <letter>' "
        "that gives the correct choice for that question.\n\n"
        "Base the quiz on this text:\n"
        f"{transformed_text}\n"
    )
    resp = client.chat.completions.create(
        model=DEFAULT_MODEL,
        temperature=0.4,
        max_tokens=900,
        messages=[
            {
                "role": "system",
                "content": "You write fair but probing MCQs with one correct answer each.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    return resp.choices[0].message.content.strip()

# -------------------------
# Transform action
# -------------------------
if st.button("✨ Transform text"):
    if not user_input.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Transforming..."):
            try:
                result = call_openai_transform(
                    user_input, learning_style, simpl_level, output_format
                )
            except Exception as e:
                st.error(f"Model error: {e}")
                st.stop()

            st.session_state.transformed_text = result

            cleaned_original = strip_markdown(user_input)
            cleaned_result = strip_markdown(result)
            st.session_state.readability = {
                "original": textstat.flesch_reading_ease(cleaned_original)
                if cleaned_original
                else 0.0,
                "simplified": textstat.flesch_reading_ease(cleaned_result)
                if cleaned_result
                else 0.0,
            }
            st.session_state.last_output_meta = {
                "learning_style": learning_style,
                "simplification_level": simpl_level,
                "output_format": output_format,
            }

            # Invalidate cached summary and quiz because the base text changed
            st.session_state.summary_text = ""
            st.session_state.summary_source_hash = ""
            st.session_state.quiz_text = ""
            st.session_state.quiz_source_hash = ""
            st.session_state.quiz_source_count = 0

# -------------------------
# Display transformed content
# -------------------------
if st.session_state.transformed_text:
    st.markdown("## 🎯 Transformed content")

    render_markdown_block(
        st.session_state.transformed_text,
        font_px=font_size,
        dyslexia_mode=dyslexia_mode,
        focus_mode=focus_mode,
    )

    st.markdown("### 📊 Readability comparison")
    st.write(
        f"**Original score:** "
        f"{st.session_state.readability.get('original', 0.0):.2f}"
    )
    st.write(
        f"**Simplified score:** "
        f"{st.session_state.readability.get('simplified', 0.0):.2f}"
    )

    if st.button("🔊 Read aloud"):
        try:
            cleaned = clean_text_for_tts(st.session_state.transformed_text)
            tmp_name = ""
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                    tmp_name = tmp.name
                tts = gTTS(text=cleaned, lang="en")
                tts.save(tmp_name)
                with open(tmp_name, "rb") as audio_file:
                    audio_bytes = audio_file.read()
                st.audio(audio_bytes, format="audio/mp3")
                st.download_button(
                    "Download MP3",
                    data=audio_bytes,
                    file_name="neurostudy_tts.mp3",
                )
            finally:
                if tmp_name and os.path.exists(tmp_name):
                    os.remove(tmp_name)
        except Exception as e:
            st.error(f"Audio generation failed: {e}")

    # Summary block with caching
    if add_summary:
        with st.expander("📌 Summary", expanded=True):
            if not st.session_state.transformed_text.strip():
                st.info("Generate the transformed content first.")
            else:
                source_hash = hash(st.session_state.transformed_text)
                if (
                    st.session_state.summary_text
                    and st.session_state.summary_source_hash == source_hash
                ):
                    summary = st.session_state.summary_text
                else:
                    try:
                        summary = call_openai_summary(st.session_state.transformed_text)
                        st.session_state.summary_text = summary
                        st.session_state.summary_source_hash = source_hash
                    except Exception as e:
                        st.error(f"Summary failed: {e}")
                        summary = ""
                if summary:
                    st.markdown(summary)

    # Quiz block with caching
    if add_quiz:
        with st.expander("🧠 Quiz", expanded=True):
            if not st.session_state.transformed_text.strip():
                st.info("Generate the transformed content first.")
            else:
                source_hash = hash(st.session_state.transformed_text)
                if (
                    st.session_state.quiz_text
                    and st.session_state.quiz_source_hash == source_hash
                    and st.session_state.quiz_source_count == quiz_count
                ):
                    quiz = st.session_state.quiz_text
                else:
                    try:
                        quiz = call_openai_quiz(
                            st.session_state.transformed_text, quiz_count
                        )
                        st.session_state.quiz_text = quiz
                        st.session_state.quiz_source_hash = source_hash
                        st.session_state.quiz_source_count = quiz_count
                    except Exception as e:
                        st.error(f"Quiz failed: {e}")
                        quiz = ""
                if quiz:
                    st.markdown(quiz)

# -------------------------
# Pomodoro panel
# -------------------------
pomodoro_tick_and_render()

# -------------------------
# Footer
# -------------------------
st.markdown("---")
st.markdown(
    """
### 💡 Study tips

- ADHD: try the Pomodoro timer in the sidebar and keep your focus sessions short and clear.
- Dyslexia: try the dyslexia friendly mode for font and spacing, and adjust the font size until reading feels smooth.
- Everyone: use the quiz after reading to check what actually stuck in your memory.
"""
)
