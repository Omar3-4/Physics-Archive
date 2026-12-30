import glob
import html as html_lib
import os
import re
import smtplib
import sys
from datetime import datetime, timedelta
from email.message import EmailMessage

import pandas as pd
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(BASE_DIR, "papers_v2.csv")
MD_DIR = os.path.join(BASE_DIR, "lectures_md")
DIGEST_DIR = os.path.join(BASE_DIR, "weekly_digests")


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


def build_index_url(github_repository):
    repo = github_repository or "Omar3-4/Physics-Archive"
    if "/" in repo:
        owner, repo_name = repo.split("/", 1)
    else:
        owner, repo_name = repo, ""
    if repo_name:
        return f"https://{owner.lower()}.github.io/{repo_name}/v2/lectures_html/index.html"
    return f"https://{owner.lower()}.github.io/v2/lectures_html/index.html"


def call_gemini(prompt, api_key, max_tokens=8192, temperature=0.3, timeout=90):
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
                    print(f"Generated weekly synthesis via {model} ({len(text)} chars)", flush=True)
                    return text
            else:
                print(f"WARNING {model} failed with HTTP {res.status_code}", flush=True)
        except Exception as e:
            print(f"WARNING {model} request exception: {e}", flush=True)
    raise RuntimeError("All Gemini models failed.")


def parse_sent_datetime(value):
    s = str(value or "").strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def select_weekly_papers(df, now=None):
    if now is None:
        now = datetime.now()
    cutoff = now - timedelta(days=7)

    sent_records = []
    for idx, row in df.iterrows():
        if str(row.get("Status", "")).strip().upper() == "SENT":
            dt = parse_sent_datetime(row.get("Sent_Date", ""))
            sent_records.append((idx, dt, row))

    if not sent_records:
        return []

    recent = [(idx, dt, row) for idx, dt, row in sent_records if dt is not None and dt >= cutoff]
    if recent:
        recent.sort(key=lambda item: item[1])
        return [row for _, _, row in recent]

    sent_records.sort(key=lambda item: (item[1] is not None, item[1] or datetime.min, item[0]))
    return [row for _, _, row in sent_records[-3:]]


def load_lecture_excerpt(paper_id, max_chars=2400):
    matches = sorted(glob.glob(os.path.join(MD_DIR, f"{paper_id}_*.md")))
    if not matches:
        return ""
    try:
        with open(matches[0], "r", encoding="utf-8") as f:
            text = f.read()
        text = re.sub(r'^---[\s\S]*?---\s*', '', text)
        return text.strip()[:max_chars]
    except OSError:
        return ""


def extract_week_title(markdown_text, fallback):
    m = re.search(r'###\s*عنوان الأسبوع\s*\n+\s*(.+)', markdown_text)
    if m:
        title = re.sub(r'[#*`]+', '', m.group(1)).strip()
        if title:
            return title
    return fallback


def markdown_to_simple_html(md_text):
    lines = md_text.splitlines()
    html_parts = []
    in_list = False

    def close_list():
        nonlocal in_list
        if in_list:
            html_parts.append("</ul>")
            in_list = False

    for raw in lines:
        line = raw.strip()
        if not line:
            close_list()
            continue

        if line.startswith("### "):
            close_list()
            heading = html_lib.escape(line[4:].strip())
            html_parts.append(
                f'<h2 style="margin:22px 0 8px;font-size:16px;color:#0f172a;'
                f'border-right:3px solid #0284c7;padding-right:10px;">{heading}</h2>'
            )
        elif line.startswith("## "):
            close_list()
            heading = html_lib.escape(line[3:].strip())
            html_parts.append(
                f'<h1 style="margin:0 0 12px;font-size:20px;color:#0f172a;">{heading}</h1>'
            )
        elif line.startswith("# "):
            close_list()
            heading = html_lib.escape(line[2:].strip())
            html_parts.append(
                f'<h1 style="margin:0 0 12px;font-size:20px;color:#0f172a;">{heading}</h1>'
            )
        elif re.match(r'^[-*]\s+', line):
            if not in_list:
                html_parts.append('<ul style="margin:0 0 16px;padding-right:20px;color:#1e293b;">')
                in_list = True
            item = html_lib.escape(re.sub(r'^[-*]\s+', '', line))
            item = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', item)
            html_parts.append(f'<li style="margin-bottom:6px;">{item}</li>')
        else:
            close_list()
            para = html_lib.escape(line)
            para = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', para)
            html_parts.append(f'<p style="margin:0 0 12px;font-size:15px;color:#1e293b;">{para}</p>')

    close_list()
    return "\n".join(html_parts)


def build_weekly_email_html(subject, papers, synthesis_md, index_url):
    paper_items = []
    for row in papers:
        pid = html_lib.escape(str(row.get("ID", "")))
        date = html_lib.escape(str(row.get("Exact Date", "")))
        sci = html_lib.escape(str(row.get("Scientist", "")).split("(")[0].strip())
        hook = html_lib.escape(str(row.get("Subject_Hook", "")).strip() or str(row.get("Original Title & English Translation", "")))
        paper_items.append(
            f'<li style="margin-bottom:6px;"><strong>{pid} ({date}) -- {sci}:</strong> {hook}</li>'
        )
    papers_list_html = "\n".join(paper_items)
    body_html = markdown_to_simple_html(synthesis_md)
    safe_subject = html_lib.escape(subject)
    safe_index_url = html_lib.escape(index_url)

    return f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
</head>
<body dir="rtl" style="margin:0;padding:16px;background:#f1f5f9;font-family:'Segoe UI',Tahoma,Arial,sans-serif;color:#0f172a;line-height:1.8;direction:rtl;text-align:right;">
  <div style="max-width:640px;margin:0 auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;overflow:hidden;">
    <div style="background:#0f172a;color:#f8fafc;padding:20px 24px;">
      <div style="font-size:12px;color:#38bdf8;margin-bottom:6px;">ملخص القوس التاريخي للأسبوع</div>
      <div style="font-size:20px;font-weight:bold;">{safe_subject}</div>
    </div>

    <div style="padding:24px;">
      <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:14px 16px;margin-bottom:20px;">
        <div style="font-size:13px;font-weight:bold;color:#475569;margin-bottom:6px;">الأوراق التي يجمعها هذا الملخص</div>
        <ul style="margin:0;padding-right:18px;font-size:14px;color:#1e293b;">
          {papers_list_html}
        </ul>
      </div>

      {body_html}

      <div style="margin:24px 0 8px;text-align:center;">
        <a href="{safe_index_url}" style="display:inline-block;background:#0f172a;color:#f8fafc;text-decoration:none;padding:12px 24px;border-radius:8px;font-weight:bold;font-size:15px;">
          افتح أرشيف المحاكاة التفاعلية
        </a>
      </div>
    </div>
  </div>
</body>
</html>
"""


def send_weekly_email(config, subject, papers, synthesis_md, digest_path, index_url):
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = f"Physics Archive <{config['gmail_user']}>"
    msg["To"] = config["subscribers"][0]
    if len(config["subscribers"]) > 1:
        msg["Bcc"] = ", ".join(config["subscribers"][1:])

    msg.set_content(f"{subject}\n\n{synthesis_md}\n\nأرشيف المحاكاة التفاعلية: {index_url}")
    msg.add_alternative(build_weekly_email_html(subject, papers, synthesis_md, index_url), subtype="html")

    if digest_path and os.path.exists(digest_path):
        with open(digest_path, "rb") as f:
            msg.add_attachment(f.read(), maintype="text", subtype="markdown", filename=os.path.basename(digest_path))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(config["gmail_user"], config["gmail_app_password"])
        smtp.send_message(msg)
    print("Weekly synthesis email sent successfully.")


def split_telegram_text(text, max_len=3900):
    chunks = []
    remaining = text.strip()
    while len(remaining) > max_len:
        split_at = remaining.rfind("\n\n", 0, max_len)
        if split_at == -1:
            split_at = remaining.rfind("\n", 0, max_len)
        if split_at == -1:
            split_at = remaining.rfind(" ", 0, max_len)
        if split_at == -1:
            split_at = max_len
        chunks.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def send_weekly_telegram(config, subject, synthesis_md, index_url):
    token = config["telegram_bot_token"]
    chat_id = config["telegram_chat_id"]
    full_text = f"ملخص الأسبوع: {subject}\n\n{synthesis_md}"
    chunks = split_telegram_text(full_text, max_len=3900)

    for i, chunk in enumerate(chunks):
        payload = {"chat_id": chat_id, "text": chunk}
        if i == len(chunks) - 1 and index_url:
            payload["reply_markup"] = {
                "inline_keyboard": [[{"text": "افتح أرشيف المحاكاة التفاعلية", "url": index_url}]]
            }
        res = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", json=payload, timeout=60)
        if res.status_code != 200:
            raise RuntimeError(
                f"Telegram weekly sendMessage failed with HTTP {res.status_code}: {res.text[:300]}"
            )
        print(f"Telegram weekly summary chunk {i + 1}/{len(chunks)} status: {res.status_code}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    config = load_env_config()
    df = pd.read_csv(CSV_FILE, dtype=str).fillna("")
    papers = select_weekly_papers(df)
    if not papers:
        print("No sent papers found in v2/papers_v2.csv yet; nothing to synthesize.")
        return

    paper_blocks = []
    for row in papers:
        pid = row.get("ID", "")
        excerpt = load_lecture_excerpt(pid)
        paper_blocks.append(
            f"- الرمز: {pid}\n"
            f"- التاريخ: {row.get('Exact Date', '')}\n"
            f"- العالم: {row.get('Scientist', '')}\n"
            f"- العنوان: {row.get('Original Title & English Translation', '')}\n"
            f"- الإسهام: {row.get('The Puzzle Piece (Specific Contribution)', '')}\n"
            f"- الجسر السببي: {row.get('Causal Bridge (Before -> After)', '')}\n"
            f"- مقتطف من المحاضرة:\n{excerpt}\n"
        )

    joined_papers = "\n---\n".join(paper_blocks)
    prompt = f"""
أنت مؤرخ علوم وأستاذ فيزياء. أمامك الأوراق العلمية التي أُرسلت هذا الأسبوع ضمن أرشيف الفيزياء التأسيسية.
اكتب ملخصاً أسبوعياً متماسكاً بالعربية العلمية الواضحة والمباشرة، بدون أي رموز تعبيرية (emoji)، وبدون مقدمات ترحيبية أو عبارات حشو.

الأوراق:
{joined_papers}

التزم تماماً بهذه العناوين الأربعة بالترتيب:

### عنوان الأسبوع
سطر واحد قصير يثير الفضول ويعبّر عن الخيط التاريخي الذي يجمع هذه الأوراق.

### القوس التاريخي للأسبوع
فقرتان إلى ثلاث فقرات واضحة تشرح كيف سلّم كل عالم الراية للذي بعده، وما المشكلة التي بدأت بها المجموعة وكيف تطوّرت أو تحوّلت.

### الفكرة المحورية المشتركة
ثلاثة أسطر مكثّفة تلخّص المبدأ الفيزيائي أو المنهجي المشترك بين هذه الأوراق.

### أسئلة اختبار فهم سريعة
ثلاثة أسئلة قصيرة تربط بين الأوراق معاً (لا مجرد تذكّر تواريخ)، يتبعها قسم صغير بعنوان:
### إجابات موجزة للمراجعة الذاتية
يحتوي إجابة مباشرة من سطرين لكل سؤال.
"""

    synthesis_md = call_gemini(prompt, api_key=config["gemini_api_key"])
    today_str = datetime.now().strftime("%Y-%m-%d")
    os.makedirs(DIGEST_DIR, exist_ok=True)
    digest_path = os.path.join(DIGEST_DIR, f"week_{today_str}.md")
    with open(digest_path, "w", encoding="utf-8") as f:
        f.write(synthesis_md + "\n")
    print(f"Saved weekly digest: {digest_path}")

    subject = extract_week_title(synthesis_md, f"ملخص القوس التاريخي للأسبوع -- {today_str}")
    index_url = build_index_url(config["github_repository"])

    send_weekly_telegram(config, subject, synthesis_md, index_url)
    if config["enable_gmail"]:
        send_weekly_email(config, subject, papers, synthesis_md, digest_path, index_url)
    else:
        print("Gmail delivery is paused (ENABLE_GMAIL=false).")


if __name__ == "__main__":
    main()
