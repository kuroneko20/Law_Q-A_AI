"""
Sinh giao diện chấm tay cục bộ (offline HTML) từ `data/human_review/spot_check_50.csv`.

Mở trực tiếp `data/human_review/spot_check_50_viewer.html` bằng Chrome / Edge:
- Giao diện 2 cột đối chiếu trực tiếp Câu hỏi + Trả lời IRAC (trái) với Văn bản luật gốc `raw_text` (phải).
- Phím tắt siêu nhanh: `1` = PASS, `2` = MINOR, `3` = FAIL, `←` / `→` chuyển câu.
- Tự động lưu tiến độ vào `localStorage` của trình duyệt (đóng mở lại không mất).
- 1 nút xuất `spot_check_50_scored.csv` (UTF-8 BOM) và `human_spot_check_stats.json`.

Cách chạy:
    python src/curation/build_spot_check_ui.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = BASE_DIR / "data" / "human_review" / "spot_check_50.csv"
DEFAULT_OUTPUT = BASE_DIR / "data" / "human_review" / "spot_check_50_viewer.html"


def render_html(records: list[dict]) -> str:
    # Thoát `</` để tuyệt đối không làm gãy thẻ `<script>` khi nhúng JSON vào HTML
    safe_json = (
        json.dumps(records, ensure_ascii=False)
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Vietnam Legal AI — Human Spot-Check (50 mẫu)</title>
<style>
  :root {{
    --bg: #f6f8fa; --card: #ffffff; --border: #d0d7de; --text: #1f2328; --muted: #59636e;
    --pass: #1a7f37; --pass-bg: #dafbe1; --minor: #9a6700; --minor-bg: #fff8c5;
    --fail: #cf222e; --fail-bg: #ffebe9; --accent: #0969da;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: "Segoe UI", system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.55; }}
  header {{ background: #0d1117; color: #fff; padding: 14px 24px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }}
  header h1 {{ margin: 0; font-size: 18px; font-weight: 600; }}
  .stats-bar {{ display: flex; gap: 10px; flex-wrap: wrap; font-size: 13px; align-items: center; }}
  .pill {{ padding: 4px 10px; border-radius: 999px; font-weight: 600; background: #21262d; color: #e6edf3; }}
  .pill.p-pass {{ background: #1a7f37; }}
  .pill.p-minor {{ background: #9a6700; }}
  .pill.p-fail {{ background: #cf222e; }}
  .container {{ max-width: 1320px; margin: 16px auto; padding: 0 18px 36px; }}
  .rubric {{ background: #eef6ff; border: 1px solid #b6d4fe; border-radius: 10px; padding: 10px 16px; font-size: 13.5px; margin-bottom: 14px; }}
  .rubric strong {{ color: #0550ae; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; margin-bottom: 12px; }}
  .nav-group, .export-group {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
  button {{ cursor: pointer; border: 1px solid var(--border); background: #fff; color: var(--text); padding: 7px 13px; border-radius: 8px; font-size: 13.5px; font-weight: 600; transition: 0.12s; }}
  button:hover {{ background: #f3f4f6; }}
  button.primary {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  button.primary:hover {{ opacity: 0.92; }}
  select {{ padding: 7px 10px; border-radius: 8px; border: 1px solid var(--border); font-size: 13.5px; background: #fff; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: start; }}
  @media (max-width: 960px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
  .meta-tags {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; font-size: 12.5px; }}
  .tag {{ background: #eaeef2; color: #24292f; padding: 3px 9px; border-radius: 6px; font-weight: 600; }}
  .tag.law {{ background: #ddf4ff; color: #0550ae; }}
  .label {{ font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin: 12px 0 4px; }}
  .question-box {{ font-size: 17px; font-weight: 600; color: #0a3069; background: #f0f6fc; padding: 12px 14px; border-radius: 8px; border-left: 4px solid var(--accent); }}
  .short-ans {{ font-size: 15px; font-weight: 700; color: #116329; background: #ecfdf3; padding: 8px 12px; border-radius: 8px; display: inline-block; }}
  .answer-box {{ white-space: pre-wrap; font-size: 14.5px; background: #fafbfc; border: 1px solid #e5e7eb; padding: 12px 14px; border-radius: 8px; }}
  .raw-box {{ white-space: pre-wrap; font-size: 14px; background: #fffdf7; border: 1px solid #eadca6; padding: 14px 16px; border-radius: 8px; max-height: 520px; overflow-y: auto; }}
  .verdict-bar {{ margin-top: 16px; background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 20px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }}
  .verdict-btns {{ display: flex; gap: 10px; flex-wrap: wrap; }}
  .v-btn {{ padding: 10px 18px; font-size: 14.5px; border-width: 2px; }}
  .v-btn.pass {{ border-color: var(--pass); color: var(--pass); }}
  .v-btn.pass.active {{ background: var(--pass); color: #fff; }}
  .v-btn.minor {{ border-color: var(--minor); color: var(--minor); }}
  .v-btn.minor.active {{ background: var(--minor); color: #fff; }}
  .v-btn.fail {{ border-color: var(--fail); color: var(--fail); }}
  .v-btn.fail.active {{ background: var(--fail); color: #fff; }}
  .note-input {{ flex: 1; min-width: 240px; padding: 10px 12px; border: 1px solid var(--border); border-radius: 8px; font-size: 14px; }}
  .dots {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 14px; }}
  .dot {{ width: 28px; height: 26px; font-size: 11.5px; font-weight: 700; border-radius: 6px; border: 1px solid var(--border); background: #fff; display: flex; align-items: center; justify-content: center; cursor: pointer; }}
  .dot.current {{ outline: 2px solid var(--accent); outline-offset: 1px; }}
  .dot.PASS {{ background: var(--pass-bg); border-color: var(--pass); color: var(--pass); }}
  .dot.MINOR {{ background: var(--minor-bg); border-color: var(--minor); color: var(--minor); }}
  .dot.FAIL {{ background: var(--fail-bg); border-color: var(--fail); color: var(--fail); }}
</style>
</head>
<body>
<header>
  <h1>Vietnam Legal AI — Phiếu Chấm Tay Độc Lập (Human Spot-Check 50 mẫu)</h1>
  <div class="stats-bar">
    <span class="pill" id="stat-progress">Đã chấm: 0/50</span>
    <span class="pill p-pass" id="stat-pass">PASS: 0</span>
    <span class="pill p-minor" id="stat-minor">MINOR: 0</span>
    <span class="pill p-fail" id="stat-fail">FAIL: 0</span>
    <span class="pill" id="stat-acc">Accuracy: —</span>
  </div>
</header>

<div class="container">
  <div class="rubric">
    <strong>4 tiêu chí chấm nhanh:</strong>
    (1) Đúng kết luận <code>Có/Không</code> hoặc đáp án cốt lõi ·
    (2) Khớp 100% con số tiền phạt / năm tù / thời hạn với <code>raw_text</code> bên phải ·
    (3) Trích dẫn đúng Điều/Khoản &amp; tên luật ·
    (4) Không bịa thêm ngoài văn bản.
    &nbsp;|&nbsp; <strong>Phím tắt:</strong> <code>1</code> = PASS · <code>2</code> = MINOR · <code>3</code> = FAIL · <code>← / →</code> = Chuyển câu.
  </div>

  <div class="toolbar">
    <div class="nav-group">
      <button onclick="move(-1)">← Câu trước</button>
      <select id="jump-select" onchange="goTo(parseInt(this.value, 10))"></select>
      <button onclick="move(1)">Câu sau →</button>
      <button onclick="goNextUnscored()">Nhảy tới câu chưa chấm</button>
    </div>
    <div class="export-group">
      <button class="primary" onclick="exportCsv()">⬇ Tải spot_check_50_scored.csv</button>
      <button class="primary" onclick="exportStatsJson()">⬇ Tải human_spot_check_stats.json</button>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="meta-tags" id="meta-tags"></div>
      <div class="label">Câu hỏi (Test)</div>
      <div class="question-box" id="q-text"></div>
      <div class="label">Đáp án ngắn (short_answer)</div>
      <div class="short-ans" id="short-text"></div>
      <div class="label">Câu trả lời đầy đủ (IRAC 3 phần)</div>
      <div class="answer-box" id="ans-text"></div>
    </div>

    <div class="card">
      <div class="label" style="margin-top:0">Văn bản luật gốc để đối chiếu (source_raw_text)</div>
      <div class="raw-box" id="raw-text"></div>
    </div>
  </div>

  <div class="verdict-bar">
    <div class="verdict-btns">
      <button class="v-btn pass" id="btn-PASS" onclick="setVerdict('PASS', true)">[1] PASS — Đúng chuẩn</button>
      <button class="v-btn minor" id="btn-MINOR" onclick="setVerdict('MINOR', true)">[2] MINOR — Đúng ý, thô câu chữ</button>
      <button class="v-btn fail" id="btn-FAIL" onclick="setVerdict('FAIL', false)">[3] FAIL — Sai pháp lý / số liệu</button>
    </div>
    <input class="note-input" id="note-input" type="text" placeholder="Ghi chú ngắn nếu MINOR hoặc FAIL (tự động lưu)..." oninput="saveNote(this.value)" />
  </div>

  <div class="dots" id="dots"></div>
</div>

<script>
const RECORDS = {safe_json};
const STORAGE_KEY = "vn_legal_ai_spot_check_50_v1";

let state = {{}};
try {{
  state = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
}} catch (e) {{
  state = {{}};
}}

// Nạp sẵn giá trị nếu CSV gốc đã từng có điểm
RECORDS.forEach(r => {{
  if (!state[r.check_id] && (r.human_verdict_PASS_or_FAIL || r.human_note)) {{
    state[r.check_id] = {{
      verdict: (r.human_verdict_PASS_or_FAIL || "").trim().toUpperCase(),
      note: r.human_note || ""
    }};
  }}
}});

let currentIdx = 0;

function persist() {{
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
}}

function formatBoldAnswer(text) {{
  const escaped = text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
  return escaped.replace(/\\*\\*(.+?)\\*\\*/g, "<strong>$1</strong>");
}}

function renderHeaderStats() {{
  let cPass = 0, cMinor = 0, cFail = 0;
  RECORDS.forEach(r => {{
    const v = (state[r.check_id] || {{}}).verdict;
    if (v === "PASS") cPass++;
    else if (v === "MINOR") cMinor++;
    else if (v === "FAIL") cFail++;
  }});
  const scored = cPass + cMinor + cFail;
  document.getElementById("stat-progress").textContent = `Đã chấm: ${{scored}}/${{RECORDS.length}}`;
  document.getElementById("stat-pass").textContent = `PASS: ${{cPass}}`;
  document.getElementById("stat-minor").textContent = `MINOR: ${{cMinor}}`;
  document.getElementById("stat-fail").textContent = `FAIL: ${{cFail}}`;
  if (scored > 0) {{
    const strictAcc = ((cPass / scored) * 100).toFixed(1);
    const acceptAcc = (((cPass + cMinor) / scored) * 100).toFixed(1);
    document.getElementById("stat-acc").textContent = `Strict: ${{strictAcc}}% | Pass+Minor: ${{acceptAcc}}%`;
  }} else {{
    document.getElementById("stat-acc").textContent = "Accuracy: —";
  }}
}}

function renderDotsAndSelect() {{
  const sel = document.getElementById("jump-select");
  const dots = document.getElementById("dots");
  sel.innerHTML = "";
  dots.innerHTML = "";
  RECORDS.forEach((r, idx) => {{
    const v = (state[r.check_id] || {{}}).verdict || "";
    const opt = document.createElement("option");
    opt.value = idx;
    opt.textContent = `${{r.check_id}} (${{r.linh_vuc}} | ${{r.question_type}})${{v ? " — " + v : ""}}`;
    if (idx === currentIdx) opt.selected = true;
    sel.appendChild(opt);

    const d = document.createElement("div");
    d.className = "dot " + (v || "") + (idx === currentIdx ? " current" : "");
    d.textContent = idx + 1;
    d.title = `${{r.check_id}}: ${{r.question}}`;
    d.onclick = () => goTo(idx);
    dots.appendChild(d);
  }});
}}

function renderCurrent() {{
  const r = RECORDS[currentIdx];
  const st = state[r.check_id] || {{ verdict: "", note: "" }};

  document.getElementById("meta-tags").innerHTML = `
    <span class="tag">${{r.check_id}} (${{currentIdx + 1}}/${{RECORDS.length}})</span>
    <span class="tag">${{r.linh_vuc}}</span>
    <span class="tag">${{r.question_type}}</span>
    <span class="tag law">${{r.law_and_article}}</span>
  `;
  document.getElementById("q-text").textContent = r.question;
  document.getElementById("short-text").textContent = r.short_answer;
  document.getElementById("ans-text").innerHTML = formatBoldAnswer(r.answer);
  document.getElementById("raw-text").textContent = r.source_raw_text;

  ["PASS", "MINOR", "FAIL"].forEach(v => {{
    document.getElementById("btn-" + v).classList.toggle("active", st.verdict === v);
  }});
  document.getElementById("note-input").value = st.note || "";

  renderHeaderStats();
  renderDotsAndSelect();
}}

function setVerdict(v, autoAdvance) {{
  const r = RECORDS[currentIdx];
  if (!state[r.check_id]) state[r.check_id] = {{ verdict: "", note: "" }};
  state[r.check_id].verdict = v;
  persist();
  if (autoAdvance && currentIdx < RECORDS.length - 1) {{
    currentIdx++;
  }}
  renderCurrent();
  if (v === "FAIL") {{
    document.getElementById("note-input").focus();
  }}
}}

function saveNote(val) {{
  const r = RECORDS[currentIdx];
  if (!state[r.check_id]) state[r.check_id] = {{ verdict: "", note: "" }};
  state[r.check_id].note = val;
  persist();
}}

function move(delta) {{
  currentIdx = Math.max(0, Math.min(RECORDS.length - 1, currentIdx + delta));
  renderCurrent();
}}

function goTo(idx) {{
  currentIdx = Math.max(0, Math.min(RECORDS.length - 1, idx));
  renderCurrent();
}}

function goNextUnscored() {{
  for (let step = 1; step <= RECORDS.length; step++) {{
    const idx = (currentIdx + step) % RECORDS.length;
    const v = (state[RECORDS[idx].check_id] || {{}}).verdict;
    if (!v) {{
      goTo(idx);
      return;
    }}
  }}
  alert("Tuyệt vời! Bạn đã chấm xong toàn bộ 50/50 mẫu.");
}}

function downloadFile(filename, content, mime) {{
  const blob = new Blob([content], {{ type: mime }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}}

function csvCell(val) {{
  return '"' + String(val ?? "").replace(/"/g, '""') + '"';
}}

function exportCsv() {{
  const headers = [
    "check_id","qa_id","linh_vuc","question_type","law_and_article",
    "question","short_answer","answer","source_raw_text",
    "human_verdict_PASS_or_FAIL","human_note"
  ];
  const lines = [headers.join(",")];
  RECORDS.forEach(r => {{
    const st = state[r.check_id] || {{ verdict: "", note: "" }};
    const row = [
      r.check_id, r.qa_id, r.linh_vuc, r.question_type, r.law_and_article,
      r.question, r.short_answer, r.answer, r.source_raw_text,
      st.verdict || "", st.note || ""
    ];
    lines.push(row.map(csvCell).join(","));
  }});
  downloadFile("spot_check_50_scored.csv", "\\uFEFF" + lines.join("\\n"), "text/csv;charset=utf-8");
}}

function exportStatsJson() {{
  let cPass = 0, cMinor = 0, cFail = 0;
  const byDomain = {{}}, byQtype = {{}}, failedItems = [];
  RECORDS.forEach(r => {{
    const st = state[r.check_id] || {{ verdict: "", note: "" }};
    const v = st.verdict || "UNSCORED";
    if (v === "PASS") cPass++;
    else if (v === "MINOR") cMinor++;
    else if (v === "FAIL") {{
      cFail++;
      failedItems.push({{ check_id: r.check_id, qa_id: r.qa_id, question: r.question, note: st.note || "" }});
    }}
    byDomain[r.linh_vuc] = byDomain[r.linh_vuc] || {{ PASS: 0, MINOR: 0, FAIL: 0, UNSCORED: 0 }};
    byDomain[r.linh_vuc][v]++;
    byQtype[r.question_type] = byQtype[r.question_type] || {{ PASS: 0, MINOR: 0, FAIL: 0, UNSCORED: 0 }};
    byQtype[r.question_type][v]++;
  }});
  const scored = cPass + cMinor + cFail;
  const payload = {{
    total_samples: RECORDS.length,
    scored_samples: scored,
    counts: {{ PASS: cPass, MINOR: cMinor, FAIL: cFail, UNSCORED: RECORDS.length - scored }},
    strict_pass_rate_pct: scored ? Number(((cPass / scored) * 100).toFixed(2)) : null,
    acceptable_pass_plus_minor_pct: scored ? Number((((cPass + cMinor) / scored) * 100).toFixed(2)) : null,
    by_domain: byDomain,
    by_question_type: byQtype,
    failed_items: failedItems
  }};
  downloadFile("human_spot_check_stats.json", JSON.stringify(payload, null, 2), "application/json;charset=utf-8");
}}

document.addEventListener("keydown", e => {{
  if (document.activeElement === document.getElementById("note-input")) return;
  if (e.key === "1") setVerdict("PASS", true);
  else if (e.key === "2") setVerdict("MINOR", true);
  else if (e.key === "3") setVerdict("FAIL", false);
  else if (e.key === "ArrowLeft") move(-1);
  else if (e.key === "ArrowRight") move(1);
}});

renderCurrent();
</script>
</body>
</html>
"""


def main() -> int:
    p = argparse.ArgumentParser(description="Sinh giao dien cham tay cuc bo cho spot_check_50.csv")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = p.parse_args()

    in_path = args.input if args.input.is_absolute() else (BASE_DIR / args.input)
    out_path = args.output if args.output.is_absolute() else (BASE_DIR / args.output)

    rows = list(csv.DictReader(in_path.open("r", encoding="utf-8-sig")))
    if not rows:
        raise RuntimeError(f"Khong co ban ghi nao trong {in_path}")

    html = render_html(rows)
    out_path.write_text(html, encoding="utf-8", newline="\n")
    print(f"[OK] Da sinh giao dien cham tay {len(rows)} mau -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
