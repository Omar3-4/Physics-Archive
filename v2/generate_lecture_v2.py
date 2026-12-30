import asyncio
import glob
import html as html_lib
import json
import os
import re
import smtplib
import subprocess
import sys
from datetime import datetime
from email.message import EmailMessage
from email.utils import make_msgid

import pandas as pd
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(BASE_DIR, "papers_v2.csv")
HEADER_TEX = os.path.join(BASE_DIR, "header.tex")
MD_DIR = os.path.join(BASE_DIR, "lectures_md")
PDF_DIR = os.path.join(BASE_DIR, "lectures_pdf")
IMG_DIR = os.path.join(BASE_DIR, "lectures_img")
HTML_DIR = os.path.join(BASE_DIR, "lectures_html")
AUDIO_DIR = os.path.join(BASE_DIR, "lectures_audio")


def load_env_config():
    enable_gmail = os.environ.get("ENABLE_GMAIL", "false").strip().lower() == "true"
    required = ["GEMINI_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"]
    if enable_gmail:
        required.extend(["GMAIL_USER", "GMAIL_APP_PASSWORD", "SUBSCRIBERS_LIST"])

    missing = [k for k in required if not os.environ.get(k, "").strip()]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")

    subscribers = [e.strip() for e in os.environ.get("SUBSCRIBERS_LIST", "").split(",") if e.strip()]
    if enable_gmail and not subscribers:
        raise RuntimeError("SUBSCRIBERS_LIST is empty while ENABLE_GMAIL=true.")

    return {
        "gemini_api_key": os.environ["GEMINI_API_KEY"].strip(),
        "enable_gmail": enable_gmail,
        "gmail_user": os.environ.get("GMAIL_USER", "").strip(),
        "gmail_app_password": os.environ.get("GMAIL_APP_PASSWORD", "").strip(),
        "subscribers": subscribers,
        "telegram_bot_token": os.environ["TELEGRAM_BOT_TOKEN"].strip(),
        "telegram_chat_id": os.environ["TELEGRAM_CHAT_ID"].strip(),
        "github_repository": os.environ.get("GITHUB_REPOSITORY", "Omar3-4/Physics-Archive").strip()
        or "Omar3-4/Physics-Archive",
    }


def get_next_paper(df):
    for col in ("Status", "Sent_Date", "Subject_Hook"):
        if col not in df.columns:
            df[col] = ""

    for idx, row in df.iterrows():
        status = str(row["Status"]).strip().upper()
        if status != "SENT":
            return idx, row
    return None, None


def build_pages_url(github_repository, base_name=None):
    repo = github_repository or "Omar3-4/Physics-Archive"
    if "/" in repo:
        owner, repo_name = repo.split("/", 1)
    else:
        owner, repo_name = repo, ""
    base_url = f"https://{owner.lower()}.github.io/{repo_name}/v2/lectures_html/" if repo_name else f"https://{owner.lower()}.github.io/v2/lectures_html/"
    if base_name:
        return f"{base_url}{base_name}.html"
    return f"{base_url}index.html"


def select_narrative_format(paper):
    title = str(paper.get("Original Title & English Translation", "")).lower()
    puzzle = str(paper.get("The Puzzle Piece (Specific Contribution)", "")).lower()
    combined = f"{title} {puzzle}"

    experimental_keywords = (
        "experiment", "empiric", "observ", "measure", "table",
        "ballistic", "pendulum", "refract", "magnet", "vacuum", "barometer"
    )
    debate_keywords = (
        "reject", "heliocentric", "refut", "aristotel", "ptolem",
        "impetus", "dialogue", "controvers"
    )

    if any(k in combined for k in experimental_keywords):
        return {
            "name": "تقرير تجربة ومعمل",
            "instruction": (
                "اعتمد أسلوب تقرير التجربة والمعمل: ابدأ بالظاهرة المرصودة والمشكلة القياسية، "
                "صف أداة القياس أو الإعداد التجريبي كما كانت في عصر المؤلف، اعرض النتائج المقاسة، "
                "ثم اربطها بالبرهان أو الاستنتاج الرياضي."
            ),
        }
    if any(k in combined for k in debate_keywords):
        return {
            "name": "مناظرة تاريخية",
            "instruction": (
                "اعتمد أسلوب المناظرة التاريخية الهادئة: اعرض حجة المذهب القديم السائد كما كان يطرحها أنصاره بإنصاف، "
                "ثم قدّم اعتراض المؤلف ونقطة الخلل الحاسمة، ثم اشرح كيف يحسم البرهان الرياضي أو الرصدي النزاع."
            ),
        }
    return {
        "name": "بناء هندسي تدريجي",
        "instruction": (
            "اعتمد أسلوب البناء الهندسي التدريجي: ابدأ من الشكل أو العلاقة الأولية البسيطة، "
            "وابنِ النتيجة خطوة فوق خطوة مع توضيح سبب كل إنشاء هندسي أو خط مساعد قبل الانتقال للخطوة التالية."
        ),
    }


def call_gemini(prompt, api_key, max_tokens=32768, temperature=0.25, timeout=90):
    models = ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3-flash-preview", "gemini-3.5-flash-lite"]
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}
        }
        try:
            print(f"Calling {model}...", flush=True)
            res = requests.post(url, json=payload, timeout=timeout)
            if res.status_code == 200:
                data = res.json()
                parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                text = "\n".join(p["text"] for p in parts if "text" in p and not p.get("thought", False)).strip()
                if len(text) > 50:
                    print(f"Generated via {model} ({len(text)} chars)", flush=True)
                    return text
            else:
                print(f"WARNING {model} failed with HTTP {res.status_code}", flush=True)
        except Exception as e:
            print(f"WARNING {model} request exception: {e}", flush=True)
    raise RuntimeError("All Gemini models failed.")


def process_multiple_diagrams(raw_text, base_name):
    os.makedirs(IMG_DIR, exist_ok=True)
    fig_blocks = re.findall(r'\[\[(FIG_\d+)\]\]\s*```python\s*([\s\S]*?)```', raw_text)
    clean_text = raw_text
    generated_figs = {}

    temp_plot_path = os.path.join(BASE_DIR, "temp_plot.py")
    for fig_id, code in fig_blocks:
        pattern = re.compile(r'\[\[' + re.escape(fig_id) + r'\]\]\s*```python\s*' + re.escape(code) + r'```')
        clean_text = pattern.sub(f"\n\n[[{fig_id}]]\n\n", clean_text, count=1)

        rel_img_path = f"lectures_img/{base_name}_{fig_id.lower()}.png"
        abs_img_path = os.path.join(BASE_DIR, rel_img_path)
        header_code = (
            "import matplotlib\n"
            "matplotlib.use('Agg')\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "plt.rcParams['font.sans-serif'] = 'DejaVu Sans'\n"
            "plt.rcParams['axes.unicode_minus'] = False\n"
        )
        plot_code = re.sub(r'plt\.show\(\)', '', code)
        plot_code = re.sub(
            r'plt\.savefig\([^\)]+\)',
            f"plt.savefig('{rel_img_path}', dpi=300, bbox_inches='tight', facecolor='white')",
            plot_code
        )
        if "plt.savefig" not in plot_code:
            plot_code += f"\nplt.savefig('{rel_img_path}', dpi=300, bbox_inches='tight', facecolor='white')\n"
        plot_code += "\nplt.close('all')\n"

        with open(temp_plot_path, "w", encoding="utf-8") as f:
            f.write(header_code + plot_code)

        try:
            res = subprocess.run(
                [sys.executable, temp_plot_path],
                capture_output=True,
                text=True,
                timeout=60,
                cwd=BASE_DIR,
            )
            if res.returncode == 0 and os.path.exists(abs_img_path):
                print(f"Generated contextual figure: {rel_img_path}")
                generated_figs[fig_id] = rel_img_path
            else:
                print(f"WARNING {fig_id} skipped due to plot error: {res.stderr[-250:]}")
        except subprocess.TimeoutExpired:
            print(f"WARNING {fig_id} skipped: timeout.")

    if os.path.exists(temp_plot_path):
        try:
            os.remove(temp_plot_path)
        except OSError:
            pass

    clean_text = re.sub(r'```python[\s\S]*?```', '', clean_text).strip()
    return clean_text, generated_figs


def sanitize_markdown_for_xelatex(text):
    # 1. توحيد صيغ الرياضيات
    text = re.sub(r'\\\[(.*?)\\\]', r'\n$$\n\1\n$$\n', text, flags=re.DOTALL)
    text = re.sub(r'\\\((.*?)\\\)', r'$\1$', text, flags=re.DOTALL)
    text = re.sub(r'([^\n])\n\$\$', r'\1\n\n$$', text)
    text = re.sub(r'\$\$\n([^\n])', r'$$\n\n\1', text)

    # 2. إزالة أي أوامر \textenglish سابقة لتجنب التكرار
    text = re.sub(r'\\textenglish\{([^}]*)\}', r'\1', text)

    # 3. اختصار عنوان المحور ليكون "البرهان" فقط
    text = re.sub(r'###\s*البرهان خطوة بخطوة بأدوات عصر المؤلف', r'### البرهان', text)

    # 4. تقسيم النص مع حماية الرياضيات والرسومات والصور
    parts = re.split(r'(\$\$[\s\S]*?\$\$|\$[^\$\n]+?\$|!\[[^\]]*\]\([^)]+\)|\[\[FIG_\d+\]\])', text)

    cmd_list = [
        "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
        "ln", "log", "exp", "lim", "sum", "int", "prod", "sqrt", "frac", "partial",
        "nabla", "infty", "alpha", "beta", "gamma", "Gamma", "delta", "Delta",
        "epsilon", "varepsilon", "zeta", "eta", "theta", "Theta", "iota", "kappa",
        "lambda", "Lambda", "mu", "nu", "xi", "Xi", "pi", "Pi", "rho", "sigma",
        "Sigma", "tau", "upsilon", "phi", "Phi", "varphi", "chi", "psi", "Psi",
        "omega", "Omega", "cdot", "times", "pm", "mp", "leq", "geq", "neq",
        "approx", "equiv", "propto", "rightarrow", "Rightarrow", "leftarrow",
        "Leftarrow", "vec", "hat", "bar", "dot", "ddot"
    ]
    cmd_names = "|".join(cmd_list)
    brace_arg = r'\{(?:[^{}]|\{[^{}]*\})*\}'
    math_cmds = re.compile(
        r'(\\(?:' + cmd_names + r')\b'
        r'(?:' + brace_arg + r'|\^' + brace_arg + r'|_' + brace_arg + r'|\^[a-zA-Z0-9]|_[a-zA-Z0-9])*)'
    )

    ascii_parens = re.compile(r'\(([\x20-\x7E]+)\)')

    for i in range(len(parts)):
        part = parts[i]
        if part.startswith("$") or part.startswith("[[FIG_") or part.startswith("!["):
            continue
        part = math_cmds.sub(r'$\1$', part)
        part = re.sub(r'(?<!\\)_', r'\\_', part)
        part = ascii_parens.sub(r'\\textenglish{(\1)}', part)
        parts[i] = part

    return "".join(parts)


def generate_interactive_html(paper_id, date, scientist, title, lecture_body, api_key):
    html_prompt = f"""
You are an expert computational physicist and scientific visualization engineer.
Build a **single-file, self-contained, interactive HTML5 Canvas demonstration** for this historical physics paper:
- Paper: {title} ({date}) by {scientist}

**CRITICAL REQUIREMENTS:**
1. Return a complete, valid, single HTML file starting with `<!DOCTYPE html>` and ending with `</html>`. Do NOT wrap in markdown fences.
2. **KaTeX & Auto-Render:** Include KaTeX CSS, JS, and auto-render extension from CDN (`https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/contrib/auto-render.min.js`). Render math equations accurately on load and on every dynamic update so NO raw `$` signs remain visible.
3. **Interactive Visual Demonstration:**
   - Left side: HTML5 `<canvas>` (#090d16 dark background) showing animated, interactive geometry with sliders and Play/Pause & Step buttons.
   - Right side: Step-by-step proof cards with concise, clear Arabic explanations (no emojis) for each geometric step.
4. Keep the HTML self-contained, mobile-responsive, and working smoothly.

LECTURE CONTENT SUMMARY:
{lecture_body[:10000]}
"""
    try:
        raw_html = call_gemini(html_prompt, api_key=api_key, max_tokens=16384, temperature=0.2, timeout=90)
        match = re.search(r'(<!DOCTYPE html[\s\S]*?</html>)', raw_html, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        if "<html" in raw_html.lower():
            start_idx = raw_html.lower().find("<html")
            end_idx = raw_html.lower().rfind("</html>")
            if start_idx != -1 and end_idx != -1:
                return "<!DOCTYPE html>\n" + raw_html[start_idx:end_idx + 7].strip()
            return raw_html.strip()
    except Exception as e:
        print(f"WARNING HTML generation failed: {e}")
    return None


def update_html_index(df, html_dir=HTML_DIR):
    os.makedirs(html_dir, exist_ok=True)
    html_files = sorted(
        os.path.basename(p)
        for p in glob.glob(os.path.join(html_dir, "*.html"))
        if os.path.basename(p).lower() != "index.html"
    )

    meta_by_id = {}
    if df is not None and not df.empty:
        for _, row in df.iterrows():
            pid = str(row.get("ID", "")).strip()
            if pid:
                meta_by_id[pid] = {
                    "date": str(row.get("Exact Date", "")).strip(),
                    "scientist": str(row.get("Scientist", "")).strip(),
                    "title": str(row.get("Original Title & English Translation", "")).strip(),
                    "hook": str(row.get("Subject_Hook", "")).strip(),
                }

    cards = []
    for fname in html_files:
        pid = fname.split("_", 1)[0]
        meta = meta_by_id.get(pid, {})
        hook = meta.get("hook") or meta.get("title") or fname.replace(".html", "").replace("_", " ")
        scientist = meta.get("scientist", "")
        date = meta.get("date", "")
        subtitle = " | ".join(x for x in (pid, date, scientist) if x)
        cards.append(
            f"""
            <a class="card" href="{html_lib.escape(fname)}">
              <div class="meta">{html_lib.escape(subtitle)}</div>
              <div class="title">{html_lib.escape(hook)}</div>
              <div class="action">افتح المحاكاة التفاعلية</div>
            </a>
            """
        )

    cards_html = "\n".join(cards) if cards else '<p class="empty">لا توجد محاكاة منشورة بعد.</p>'
    index_html = f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>مختبرات أرشيف الفيزياء التفاعلية</title>
  <style>
    :root {{
      --bg: #0f172a;
      --surface: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 32px 16px;
      background: var(--bg);
      color: var(--text);
      font-family: "Segoe UI", Tahoma, Arial, sans-serif;
      line-height: 1.7;
    }}
    .container {{ max-width: 920px; margin: 0 auto; }}
    h1 {{ margin: 0 0 8px; font-size: 1.8rem; }}
    p.lead {{ margin: 0 0 28px; color: var(--muted); }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
      gap: 16px;
    }}
    .card {{
      display: block;
      text-decoration: none;
      color: inherit;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
      transition: border-color 0.15s ease, transform 0.15s ease;
    }}
    .card:hover {{
      border-color: var(--accent);
      transform: translateY(-2px);
    }}
    .meta {{ color: var(--muted); font-size: 0.85rem; margin-bottom: 8px; }}
    .title {{ font-size: 1.05rem; font-weight: 600; margin-bottom: 14px; }}
    .action {{ color: var(--accent); font-size: 0.9rem; font-weight: 600; }}
    .empty {{ color: var(--muted); }}
  </style>
</head>
<body>
  <div class="container">
    <h1>مختبرات أرشيف الفيزياء التفاعلية</h1>
    <p class="lead">النسخة الثانية من الأرشيف: محاكاة هندسية وفيزيائية تفاعلية لكل ورقة علمية.</p>
    <div class="grid">
      {cards_html}
    </div>
  </div>
</body>
</html>
"""
    index_path = os.path.join(html_dir, "index.html")
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(index_html)
    print(f"Updated interactive HTML index: {index_path} ({len(html_files)} lab(s))")
    return index_path


def _extract_json_object(raw_text):
    text = raw_text.strip()
    text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s*```$', '', text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            return json.loads(match.group(0))
    raise ValueError("No valid JSON object found in Gemini response.")


def _default_companion_package(paper, lecture_body):
    scientist_short = str(paper["Scientist"]).split("(")[0].strip()
    date = str(paper["Exact Date"]).strip()
    puzzle = str(paper["The Puzzle Piece (Specific Contribution)"]).strip()
    bridge = str(paper["Causal Bridge (Before -> After)"]).strip()

    plain_summary = re.sub(r'\$+[^$]*\$+', '', lecture_body)
    plain_summary = re.sub(r'\[\[FIG_\d+\]\]', '', plain_summary)
    plain_summary = re.sub(r'[#*`]+', '', plain_summary)
    plain_summary = re.sub(r'\s+', ' ', plain_summary).strip()

    return {
        "subject_hook": f"كيف غيّر {scientist_short} في عام {date} فهمنا للحركة والفيزياء؟",
        "problem_hook": f"في عام {date} واجه العلماء مأزقاً واضحاً حول هذا العمل العلمي. الإسهام الأساسي: {puzzle}.",
        "core_insight": plain_summary[:450] if plain_summary else puzzle,
        "modern_bridge": bridge or "هذا العمل مهّد مباشرة للصياغة الفيزيائية الحديثة التي ندرسها اليوم.",
        "open_question": "ما الافتراض الخفي الذي بقي في هذا العمل وانتظر عالماً لاحقاً لتجاوزه؟",
        "audio_script": plain_summary[:2600] if plain_summary else f"نستعرض اليوم عمل {scientist_short} في عام {date}. {puzzle}",
    }


def generate_companion_package(paper, lecture_body, api_key):
    fallback = _default_companion_package(paper, lecture_body)
    prompt = f"""
أنت محرر علمي تكتب ملخصاً موجزاً للبريد الإلكتروني ونصاً صوتياً مسموعاً باللغة العربية العلمية الواضحة والمباشرة.
بدون أي رموز تعبيرية (emoji)، وبدون أي حشو أو عبارات إنشائية أو مقدمات ترحيبية.

بيانات الورقة:
- الرمز: {paper["ID"]}
- التاريخ: {paper["Exact Date"]}
- العالم: {paper["Scientist"]}
- العنوان: {paper["Original Title & English Translation"]}
- الإسهام: {paper["The Puzzle Piece (Specific Contribution)"]}
- الجسر السببي: {paper["Causal Bridge (Before -> After)"]}

المطلوب: أعد كائن JSON فقط (دون أي نص خارجه) يحتوي المفاتيح الستة التالية باللغة العربية:
- "subject_hook": عنوان بريد يثير الفضول العلمي بصياغة سؤال أو فكرة مفاجئة (أقل من 12 كلمة، بدون رمز الورقة أو التاريخ في البداية، بدون إيموجي).
- "problem_hook": جملتان إلى ثلاث جمل تضع القارئ مباشرة داخل المأزق التاريخي قبل الحل.
- "core_insight": ثلاث إلى أربع جمل تشرح الفكرة الجوهرية للحل ببداهة ووضوح دون معادلات معقدة.
- "modern_bridge": جملتان تربطان هذه النتيجة بالفيزياء الحديثة اليوم.
- "open_question": سؤال واحد معلّق يربط هذه الورقة بالخطوة التالية في تاريخ الفيزياء.
- "audio_script": نص صوتي سردي مدته نحو 4 دقائق (500 إلى 650 كلمة عربية طبيعية مكتوبة للأذن لا للعين، بدون رموز رياضية أو علامات دولار أو أقواس تقنية أو تنسيق Markdown)، يروي القصة العلمية والمأزق والفكرة الأساسية والحدس الفيزيائي.

محتوى المحاضرة للاستناد إليه:
{lecture_body[:12000]}
"""
    try:
        raw = call_gemini(prompt, api_key=api_key, max_tokens=8192, temperature=0.35, timeout=90)
        parsed = _extract_json_object(raw)
        result = {}
        for key in fallback:
            val = str(parsed.get(key, "")).strip()
            result[key] = val if len(val) > 5 else fallback[key]
        return result
    except Exception as e:
        print(f"WARNING Companion package generation fell back to defaults: {e}")
        return fallback


async def _synthesize_edge_tts(text, out_path, voice="ar-SA-HamedNeural", timeout=45):
    import edge_tts
    communicate = edge_tts.Communicate(text, voice=voice)
    await asyncio.wait_for(communicate.save(out_path), timeout=timeout)


def generate_audio_briefing(audio_script, out_path, voice="ar-SA-HamedNeural"):
    if not audio_script or len(audio_script.strip()) < 40:
        print("WARNING Audio script too short; skipping TTS.", flush=True)
        return False
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    clean_script = re.sub(r'\$+[^$]*\$+', '', audio_script)
    clean_script = re.sub(r'[#*`_\[\]]+', ' ', clean_script)
    clean_script = re.sub(r'\s+', ' ', clean_script).strip()
    try:
        print("Generating audio briefing via edge-tts...", flush=True)
        asyncio.run(_synthesize_edge_tts(clean_script, out_path, voice=voice, timeout=45))
        if os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
            print(f"Generated audio briefing: {out_path} ({os.path.getsize(out_path)} bytes)", flush=True)
            return True
        print("WARNING Audio output file was missing or too small.", flush=True)
    except asyncio.TimeoutError:
        print("WARNING Audio briefing skipped: edge-tts timed out after 45s.", flush=True)
    except Exception as e:
        print(f"WARNING Audio briefing skipped due to error: {e}", flush=True)
    return False


def build_email_html(paper, narrative_name, companion, lab_url=None, inline_cid=None):
    paper_id = html_lib.escape(str(paper["ID"]))
    date = html_lib.escape(str(paper["Exact Date"]))
    scientist = html_lib.escape(str(paper["Scientist"]).split("(")[0].strip())
    title = html_lib.escape(str(paper["Original Title & English Translation"]))
    link = html_lib.escape(str(paper["Primary Archival Link / Reference"]))
    badge = html_lib.escape(narrative_name)

    problem_hook = html_lib.escape(companion["problem_hook"])
    core_insight = html_lib.escape(companion["core_insight"])
    modern_bridge = html_lib.escape(companion["modern_bridge"])
    open_question = html_lib.escape(companion["open_question"])

    img_block = ""
    if inline_cid:
        cid_clean = inline_cid.strip("<>")
        img_block = f"""
        <div style="margin:20px 0;text-align:center;">
          <img src="cid:{cid_clean}" alt="الشكل التوضيحي" style="max-width:100%;height:auto;border:1px solid #cbd5e1;border-radius:8px;" />
        </div>
        """

    cta_block = ""
    if lab_url:
        safe_url = html_lib.escape(lab_url)
        cta_block = f"""
        <div style="margin:24px 0;text-align:center;">
          <a href="{safe_url}" style="display:inline-block;background:#0f172a;color:#f8fafc;text-decoration:none;padding:12px 24px;border-radius:8px;font-weight:bold;font-size:15px;">
            افتح المحاكاة التفاعلية
          </a>
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
</head>
<body dir="rtl" style="margin:0;padding:16px;background:#f1f5f9;font-family:'Segoe UI',Tahoma,Arial,sans-serif;color:#0f172a;line-height:1.8;direction:rtl;text-align:right;">
  <div style="max-width:640px;margin:0 auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;overflow:hidden;">
    <div style="background:#0f172a;color:#f8fafc;padding:20px 24px;">
      <div style="font-size:12px;color:#94a3b8;margin-bottom:6px;">
        <span style="display:inline-block;background:#1e293b;color:#38bdf8;padding:2px 8px;border-radius:4px;margin-left:8px;">{badge}</span>
        <span>{paper_id} | {date}</span>
      </div>
      <div style="font-size:20px;font-weight:bold;margin-bottom:4px;">{scientist}</div>
      <div style="font-size:13px;color:#cbd5e1;" dir="ltr">{title}</div>
    </div>

    <div style="padding:24px;">
      <h2 style="margin:0 0 8px;font-size:16px;color:#0f172a;border-right:3px solid #0284c7;padding-right:10px;">المأزق قبل الحل</h2>
      <p style="margin:0 0 20px;font-size:15px;color:#1e293b;">{problem_hook}</p>

      <h2 style="margin:0 0 8px;font-size:16px;color:#0f172a;border-right:3px solid #0f172a;padding-right:10px;">الفكرة الجوهرية</h2>
      <p style="margin:0 0 16px;font-size:15px;color:#1e293b;">{core_insight}</p>

      {img_block}

      <h2 style="margin:20px 0 8px;font-size:16px;color:#0f172a;border-right:3px solid #475569;padding-right:10px;">العدسة الحديثة</h2>
      <p style="margin:0 0 20px;font-size:15px;color:#334155;">{modern_bridge}</p>

      <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:14px 16px;margin:20px 0;">
        <div style="font-size:13px;font-weight:bold;color:#475569;margin-bottom:4px;">السؤال المعلّق</div>
        <div style="font-size:15px;color:#0f172a;">{open_question}</div>
      </div>

      {cta_block}
    </div>

    <div style="background:#f8fafc;border-top:1px solid #e2e8f0;padding:14px 24px;font-size:12px;color:#64748b;">
      <div>المرفقات: نسخة PDF بالبرهان الكامل، نسخة Markdown، والملخص الصوتي إن توفر.</div>
      <div style="margin-top:6px;">المصدر الأرشيفي: <a href="{link}" style="color:#0284c7;">{link}</a></div>
    </div>
  </div>
</body>
</html>
"""


def send_html_email(config, paper, narrative_name, companion, base_name, pdf_path, md_path, fig1_abs=None, audio_path=None, lab_url=None):
    msg = EmailMessage()
    msg["Subject"] = companion["subject_hook"]
    msg["From"] = f"Physics Archive <{config['gmail_user']}>"
    msg["To"] = config["subscribers"][0]
    if len(config["subscribers"]) > 1:
        msg["Bcc"] = ", ".join(config["subscribers"][1:])

    plain_lines = [
        f"{companion['subject_hook']}",
        f"{paper['ID']} | {paper['Exact Date']} | {str(paper['Scientist']).split('(')[0].strip()}",
        f"القالب: {narrative_name}",
        "",
        "المأزق قبل الحل:",
        companion["problem_hook"],
        "",
        "الفكرة الجوهرية:",
        companion["core_insight"],
        "",
        "العدسة الحديثة:",
        companion["modern_bridge"],
        "",
        "السؤال المعلّق:",
        companion["open_question"],
    ]
    if lab_url:
        plain_lines.extend(["", f"رابط المحاكاة التفاعلية: {lab_url}"])
    plain_lines.extend(["", f"المصدر الأرشيفي: {paper['Primary Archival Link / Reference']}"])
    msg.set_content("\n".join(plain_lines))

    inline_cid = None
    if fig1_abs and os.path.exists(fig1_abs):
        inline_cid = make_msgid(domain="physics-archive.local")

    html_body = build_email_html(paper, narrative_name, companion, lab_url=lab_url, inline_cid=inline_cid)
    msg.add_alternative(html_body, subtype="html")

    if inline_cid and fig1_abs and os.path.exists(fig1_abs):
        with open(fig1_abs, "rb") as f:
            img_bytes = f.read()
        html_part = msg.get_payload()[1]
        html_part.add_related(img_bytes, maintype="image", subtype="png", cid=inline_cid, filename=os.path.basename(fig1_abs))

    if pdf_path and os.path.exists(pdf_path):
        with open(pdf_path, "rb") as f:
            msg.add_attachment(f.read(), maintype="application", subtype="pdf", filename=f"{base_name}.pdf")
    if md_path and os.path.exists(md_path):
        with open(md_path, "rb") as f:
            msg.add_attachment(f.read(), maintype="text", subtype="markdown", filename=f"{base_name}.md")
    if audio_path and os.path.exists(audio_path):
        with open(audio_path, "rb") as f:
            msg.add_attachment(f.read(), maintype="audio", subtype="mpeg", filename=f"{base_name}.mp3")

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(config["gmail_user"], config["gmail_app_password"])
        smtp.send_message(msg)
    print("HTML email sent successfully.")


def build_telegram_messages(paper, narrative_name, companion, has_fig1=False):
    subject_hook = html_lib.escape(str(companion.get("subject_hook", "")).strip())
    paper_id = html_lib.escape(str(paper.get("ID", "")).strip())
    date = html_lib.escape(str(paper.get("Exact Date", "")).strip())
    scientist = html_lib.escape(str(paper.get("Scientist", "")).split("(")[0].strip())
    badge = html_lib.escape(str(narrative_name).strip())
    problem_hook = html_lib.escape(str(companion.get("problem_hook", "")).strip())
    core_insight = html_lib.escape(str(companion.get("core_insight", "")).strip())
    modern_bridge = html_lib.escape(str(companion.get("modern_bridge", "")).strip())
    open_question = html_lib.escape(str(companion.get("open_question", "")).strip())
    link = html_lib.escape(str(paper.get("Primary Archival Link / Reference", "")).strip())

    meta_line = f"{paper_id} | {date} | {scientist} | {badge}"

    if has_fig1:
        photo_caption = (
            f"<b>{subject_hook}</b>\n"
            f"{meta_line}\n\n"
            f"<b>المأزق قبل الحل</b>\n"
            f"{problem_hook}"
        )
        if len(photo_caption) > 1000:
            photo_caption = photo_caption[:997].rsplit(" ", 1)[0] + "..."

        text_message = (
            f"<b>الفكرة الجوهرية</b>\n"
            f"{core_insight}\n\n"
            f"<b>العدسة الحديثة</b>\n"
            f"{modern_bridge}\n\n"
            f"<b>السؤال المعلّق</b>\n"
            f"{open_question}\n\n"
            f"المصدر الأرشيفي: {link}"
        )
        if len(text_message) > 4000:
            text_message = text_message[:3997].rsplit(" ", 1)[0] + "..."

        return {"photo_caption": photo_caption, "text_message": text_message}

    text_message = (
        f"<b>{subject_hook}</b>\n"
        f"{meta_line}\n\n"
        f"<b>المأزق قبل الحل</b>\n"
        f"{problem_hook}\n\n"
        f"<b>الفكرة الجوهرية</b>\n"
        f"{core_insight}\n\n"
        f"<b>العدسة الحديثة</b>\n"
        f"{modern_bridge}\n\n"
        f"<b>السؤال المعلّق</b>\n"
        f"{open_question}\n\n"
        f"المصدر الأرشيفي: {link}"
    )
    if len(text_message) > 4000:
        text_message = text_message[:3997].rsplit(" ", 1)[0] + "..."

    return {"photo_caption": None, "text_message": text_message}


def send_telegram_update(config, paper, narrative_name, companion, pdf_path, fig1_abs=None, audio_path=None, lab_url=None):
    token = config["telegram_bot_token"]
    chat_id = config["telegram_chat_id"]
    api_base = f"https://api.telegram.org/bot{token}"

    has_fig1 = bool(fig1_abs and os.path.exists(fig1_abs))
    messages = build_telegram_messages(paper, narrative_name, companion, has_fig1=has_fig1)

    reply_markup = None
    if lab_url:
        reply_markup = json.dumps(
            {"inline_keyboard": [[{"text": "افتح المحاكاة التفاعلية", "url": lab_url}]]},
            ensure_ascii=False,
        )

    if has_fig1:
        with open(fig1_abs, "rb") as f:
            res_photo = requests.post(
                f"{api_base}/sendPhoto",
                data={
                    "chat_id": chat_id,
                    "caption": messages["photo_caption"],
                    "parse_mode": "HTML",
                },
                files={"photo": f},
                timeout=60,
            )
        if res_photo.status_code != 200:
            raise RuntimeError(
                f"Telegram sendPhoto failed with HTTP {res_photo.status_code}: {res_photo.text[:300]}"
            )
        print(f"Telegram photo status: {res_photo.status_code}")

    text_payload = {
        "chat_id": chat_id,
        "text": messages["text_message"],
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_markup:
        text_payload["reply_markup"] = reply_markup

    res_text = requests.post(f"{api_base}/sendMessage", data=text_payload, timeout=60)
    if res_text.status_code != 200:
        raise RuntimeError(
            f"Telegram sendMessage failed with HTTP {res_text.status_code}: {res_text.text[:300]}"
        )
    print(f"Telegram message status: {res_text.status_code}")

    if audio_path and os.path.exists(audio_path):
        try:
            with open(audio_path, "rb") as f:
                res = requests.post(
                    f"{api_base}/sendAudio",
                    data={"chat_id": chat_id, "title": companion["subject_hook"][:60], "performer": "Physics Archive"},
                    files={"audio": f},
                    timeout=120,
                )
            print(f"Telegram audio status: {res.status_code}")
        except Exception as e:
            print(f"WARNING Telegram audio upload failed: {e}")

    if pdf_path and os.path.exists(pdf_path):
        try:
            with open(pdf_path, "rb") as f:
                res = requests.post(
                    f"{api_base}/sendDocument",
                    data={"chat_id": chat_id, "caption": f"البرهان الكامل: {paper['ID']}"},
                    files={"document": f},
                    timeout=120,
                )
            print(f"Telegram PDF status: {res.status_code}")
        except Exception as e:
            print(f"WARNING Telegram PDF upload failed: {e}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    config = load_env_config()
    df = pd.read_csv(CSV_FILE, dtype=str).fillna("")
    idx, paper = get_next_paper(df)
    if paper is None:
        print("All papers in v2/papers_v2.csv have been sent.")
        return

    paper_id = paper["ID"]
    date = paper["Exact Date"]
    scientist = paper["Scientist"]
    title = paper["Original Title & English Translation"]
    venue = paper["Publication Venue / Academy Archive"]
    puzzle = paper["The Puzzle Piece (Specific Contribution)"]
    bridge = paper["Causal Bridge (Before -> After)"]
    link = paper["Primary Archival Link / Reference"]

    narrative = select_narrative_format(paper)
    print(f"Selected paper {paper_id} ({date}) with format: {narrative['name']}")

    title_match = re.search(r'\(([^)]+)\)', title)
    if title_match:
        english_title = title_match.group(1).strip()
        latin_title = title[:title_match.start()].strip()
    else:
        english_title = title
        latin_title = title

    prompt = f"""
أنت أستاذ فيزياء ومؤرخ علوم تشرح الأوراق العلمية التأسيسية بأسلوب علمي عربي واضح ومباشر، لطالب فيزياء يريد فهم خطوات البرهان بأدوات عصر المؤلف.

بيانات العمل العلمي:
- الرمز الأرشيفي: {paper_id}
- التاريخ: {date}
- العالم: {scientist}
- العنوان الأصلي: {latin_title}
- الترجمة الإنجليزية للعنوان: {english_title}
- جهة النشر: {venue}
- الإسهام المحدد: {puzzle}
- الرابط السببي: {bridge}
- الرابط الأرشيفي: {link}

القالب السردي المختار لهذه الورقة: {narrative['name']}
توجيه القالب: {narrative['instruction']}

قواعد الأسلوب والمحتوى:
1. اكتب بلغة عربية علمية طبيعية ومباشرة بدون تقعر أو كلمات مهجورة.
2. لا تستخدم أي رموز تعبيرية (emoji).
3. لا تضع جدولاً منفصلاً للرموز؛ عرّف كل رمز فور ظهوره في سياقه.
4. التزم حرفياً بأدوات عصر المؤلف ({date}).
5. صمم رسمتين أو ثلاث رسمات توضيحية باستخدام علامات [[FIG_1]] و [[FIG_2]] و [[FIG_3]] متبوعة ببلوك كود بايثون ` ```python ... ``` ` يرسم الشكل ويحفظه بـ `plt.savefig('fig.png')`. التسميات داخل الرسمة بالإنجليزية فقط.
6. عنوان قسم البرهان يجب أن يكون: `### البرهان` فقط.

قسّم الشرح وفق هذه العناوين الثمانية بالترتيب:
1. `### المأزق قبل الحل` (ضع القارئ مباشرة داخل المشكلة العلمية الحقيقية التي واجهت المؤلف في {date} دون مقدمات ترحيبية، واذكر عنوان العمل بالعربية والإنجليزية).
2. `### صوت المؤلف` (اقتباس مترجم ومحدد من النص الأصلي مع ذكر الكتاب أو الفصل).
3. `### الأسس والفروض` (المسلّمات أو الإعداد التجريبي الذي انطلق منه المؤلف، مع الرسمة الأولى [[FIG_1]]).
4. `### البرهان` (البرهان الكامل خطوة بخطوة مع الرسمة الثانية [[FIG_2]]).
5. `### التطبيق العملي` (تطبيق عددي ملموس بأرقام المؤلف أو عصره مع رسمة ثالثة [[FIG_3]] إن لزم).
6. `### العدسة الحديثة` (3 إلى 5 أسطر لصياغة النتيجة بأدوات الفيزياء الحديثة).
7. `### الثغرة التي لم يرها المؤلف` (افتراض أو خطأ محدد اكتشفه العلم لاحقاً ومن كشفه).
8. `### السؤال المعلَّق` (سؤال ختامي مفتوح يربط بالورقة التالية: {bridge}).

قواعد المعادلات:
- ضع كل معادلة سطرية بين `$ ... $` وكل معادلة مستقلة بين `$$ ... $$` مع سطر فارغ قبلها وبعدها.
- لا تضع أي كلمة عربية داخل علامات `$ ... $` أو `$$ ... $$` إطلاقاً.
"""

    raw_response = call_gemini(prompt, api_key=config["gemini_api_key"], timeout=120)

    for d in (MD_DIR, PDF_DIR, IMG_DIR, HTML_DIR, AUDIO_DIR):
        os.makedirs(d, exist_ok=True)

    clean_author = re.sub(r'[^a-zA-Z0-9]', '_', scientist.split('(')[0].strip())
    clean_date = re.sub(r'[^0-9\-]', '', str(date))
    base_name = f"{paper_id}_{clean_date}_{clean_author}"

    md_path = os.path.join(MD_DIR, f"{base_name}.md")
    pdf_path = os.path.join(PDF_DIR, f"{base_name}.pdf")
    html_path = os.path.join(HTML_DIR, f"{base_name}.html")
    audio_path = os.path.join(AUDIO_DIR, f"{base_name}.mp3")

    raw_lecture_body, generated_figs = process_multiple_diagrams(raw_response, base_name)
    raw_lecture_body = re.sub(r'###\s*البرهان خطوة بخطوة بأدوات عصر المؤلف', r'### البرهان', raw_lecture_body)

    interactive_html = generate_interactive_html(
        paper_id, date, scientist, title, raw_lecture_body, api_key=config["gemini_api_key"]
    )
    has_html = False
    lab_url = None
    if interactive_html and len(interactive_html) > 200:
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(interactive_html)
        has_html = True
        lab_url = build_pages_url(config["github_repository"], base_name)
        print(f"Generated Interactive HTML: {html_path}")
    else:
        print("WARNING Interactive HTML was not generated.")

    clean_latex_body = sanitize_markdown_for_xelatex(raw_lecture_body)
    for fig_id, rel_img_path in generated_figs.items():
        fig_num = fig_id.split("_")[1]
        latex_fig = (
            f"\n\\begin{{figure}}[H]\n"
            f"\\centering\n"
            f"\\includegraphics[width=0.86\\textwidth]{{{rel_img_path}}}\n"
            f"\\caption{{Figure {fig_num} ({paper_id})}}\n"
            f"\\end{{figure}}\n"
        )
        clean_latex_body = clean_latex_body.replace(f"[[{fig_id}]]", latex_fig)
    clean_latex_body = re.sub(r'\[\[FIG_\d+\]\]', '', clean_latex_body)

    safe_title = title.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
    safe_scientist = scientist.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
    safe_venue = venue.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
    safe_puzzle = puzzle.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
    safe_bridge = bridge.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")

    header_block = f"""---
id: "{paper_id}"
date: "{date}"
scientist: "{scientist}"
title: "{title}"
format: "{narrative['name']}"
---

\\begin{{center}}
\\Large\\textbf{{{safe_title}}}
\\end{{center}}

\\vspace{{0.5em}}

* **المؤلف:** \\textenglish{{{safe_scientist}}} | **التاريخ:** {date}
* **القالب السردي:** {narrative['name']}
* **جهة النشر:** \\textenglish{{{safe_venue}}}
* **ملخص الإسهام:** \\textenglish{{{safe_puzzle}}}
* **الأثر التاريخي:** \\textenglish{{{safe_bridge}}}
* **الرابط الأرشيفي:** <{link}>

---

{clean_latex_body}
"""
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(header_block)

    pandoc_cmd = [
        "pandoc", md_path,
        "-o", pdf_path,
        "--pdf-engine=xelatex",
        "--pdf-engine-opt=-interaction=nonstopmode",
        "-H", HEADER_TEX,
        "-V", "dir=rtl"
    ]
    fallback_cmd = [
        "pandoc", md_path,
        "-f", "markdown-raw_tex",
        "-o", pdf_path,
        "--pdf-engine=xelatex",
        "--pdf-engine-opt=-interaction=nonstopmode",
        "-H", HEADER_TEX,
        "-V", "dir=rtl"
    ]
    try:
        result = subprocess.run(pandoc_cmd, capture_output=True, text=True, cwd=BASE_DIR, timeout=90)
        needs_fallback = result.returncode != 0
        err_tail = result.stderr[-500:] if result.returncode != 0 else ""
    except subprocess.TimeoutExpired:
        needs_fallback = True
        err_tail = "Primary XeLaTeX compilation timed out after 90s."

    if needs_fallback:
        print("WARNING XeLaTeX syntax issue or timeout, retrying without raw_tex...", flush=True)
        print(err_tail, flush=True)
        subprocess.run(fallback_cmd, check=True, cwd=BASE_DIR, timeout=90)
    print(f"Compiled Vector PDF: {pdf_path}", flush=True)

    obsidian_body = raw_lecture_body
    for fig_id, rel_img_path in generated_figs.items():
        fig_num = fig_id.split("_")[1]
        obsidian_body = obsidian_body.replace(f"[[{fig_id}]]", f"\n![Figure {fig_num}](../{rel_img_path})\n")
    obsidian_body = re.sub(r'\[\[FIG_\d+\]\]', '', obsidian_body)

    obsidian_md = f"""---
id: "{paper_id}"
date: "{date}"
scientist: "{scientist}"
title: "{title}"
venue: "{venue}"
link: "{link}"
format: "{narrative['name']}"
---

# {title}

* **المؤلف:** {scientist} | **التاريخ:** {date}
* **القالب السردي:** {narrative['name']}
* **جهة النشر:** {venue}
* **ملخص الإسهام:** {puzzle}
* **الأثر التاريخي:** {bridge}
* **الرابط الأرشيفي:** <{link}>

---

{obsidian_body}
"""
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(obsidian_md)

    companion = generate_companion_package(paper, raw_lecture_body, api_key=config["gemini_api_key"])
    has_audio = generate_audio_briefing(companion["audio_script"], audio_path)

    fig1_abs = None
    if "FIG_1" in generated_figs:
        fig1_abs = os.path.join(BASE_DIR, generated_figs["FIG_1"])
    elif generated_figs:
        first_rel = next(iter(generated_figs.values()))
        fig1_abs = os.path.join(BASE_DIR, first_rel)

    df.at[idx, "Status"] = "SENT"
    df.at[idx, "Sent_Date"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    df.at[idx, "Subject_Hook"] = companion["subject_hook"]

    if has_html:
        update_html_index(df, html_dir=HTML_DIR)

    send_telegram_update(
        config=config,
        paper=paper,
        narrative_name=narrative["name"],
        companion=companion,
        pdf_path=pdf_path,
        fig1_abs=fig1_abs,
        audio_path=audio_path if has_audio else None,
        lab_url=lab_url,
    )

    if config["enable_gmail"]:
        send_html_email(
            config=config,
            paper=paper,
            narrative_name=narrative["name"],
            companion=companion,
            base_name=base_name,
            pdf_path=pdf_path,
            md_path=md_path,
            fig1_abs=fig1_abs,
            audio_path=audio_path if has_audio else None,
            lab_url=lab_url,
        )
    else:
        print("Gmail delivery is paused (ENABLE_GMAIL=false).")

    df.to_csv(CSV_FILE, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
