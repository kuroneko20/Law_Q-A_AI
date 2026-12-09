"""
Sinh tự động file Google Apps Script (`create_google_forms.gs`) từ 7 gói `data/human_review/packs/pack_*.csv`.

Khi dán `create_google_forms.gs` vào https://script.new và chạy hàm `createAllLegalForms()`:
- Tự động tạo thư mục `Vietnam_Legal_AI_Forms` trên Google Drive.
- Tự động tạo 7 Google Forms (mỗi Form 12 tình huống đa lĩnh vực, mọi câu đều KHÔNG bắt buộc).
- Tự động tạo 1 Google Sheet tổng hợp (`Vietnam_Legal_AI_Responses`) liên kết sẵn cả 7 Form.
- Lưu danh sách 7 đường link chia sẻ vào `form_links.txt` trên Drive và in ra Execution Log.
- Kèm sẵn hàm `exportAllResponsesToCsv()` để xuất toàn bộ câu trả lời về 1 file CSV chuẩn cho Chặng 2.

Cách chạy:
    python src/curation/generate_gforms_script.py
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PACKS_DIR = BASE_DIR / "data" / "human_review" / "packs"
DEFAULT_OUT_FILE = DEFAULT_PACKS_DIR / "create_google_forms.gs"

DOMAIN_LABELS: dict[str, str] = {
    "giao_thong": "Giao thông đường bộ",
    "hinh_su_dan_su": "Hình sự & Dân sự",
    "kinh_te": "Kinh tế – Doanh nghiệp – Đầu tư",
    "y_te": "Y tế – Khám chữa bệnh",
}


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("generate_gforms_script")


def load_packs(packs_dir: Path) -> list[dict]:
    csv_files = sorted(packs_dir.glob("pack_*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"Khong tim thay file `pack_*.csv` trong {packs_dir}. "
            "Hay chay `python src/curation/prepare_human_kit.py` truoc."
        )

    packs: list[dict] = []
    for idx, cf in enumerate(csv_files, start=1):
        rows = list(csv.DictReader(cf.open("r", encoding="utf-8-sig")))
        items = []
        for r in rows:
            items.append(
                {
                    "topic_id": r["topic_id"].strip(),
                    "split_origin": r["split_origin"].strip(),
                    "hop_type": r["hop_type"].strip(),
                    "linh_vuc": r["linh_vuc"].strip(),
                    "domain_label": DOMAIN_LABELS.get(r["linh_vuc"].strip(), r["linh_vuc"].strip()),
                    "law_and_articles": r["law_and_articles"].strip(),
                    "situation_summary": r["situation_summary"].strip(),
                    "penalty_info": r["penalty_info"].strip(),
                }
            )
        packs.append(
            {
                "pack_index": idx,
                "pack_name": cf.stem,
                "title": f"Vietnam Legal AI — Khảo sát Câu hỏi Pháp lý Thực tế (Gói {idx:02d})",
                "items": items,
            }
        )
    return packs


def render_apps_script(packs: list[dict]) -> str:
    # Nhúng JSON an toàn tuyệt đối (thoát </script> và ký tự line separator hiếm gặp)
    packs_json = (
        json.dumps(packs, ensure_ascii=False, indent=2)
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )

    return f"""/**
 * Tự động tạo {len(packs)} Google Forms thu thập câu hỏi pháp lý đời thường cho dự án Vietnam Legal AI.
 *
 * HƯỚNG DẪN CHẠY (chỉ mất ~1 phút):
 * 1. Mở https://script.new -> Xóa toàn bộ code mặc định và dán toàn bộ nội dung file này vào.
 * 2. Nhấn Ctrl+S để lưu dự án (đặt tên bất kỳ, vd: Vietnam_Legal_AI_Forms).
 * 3. Ở thanh trên cùng, chọn hàm `createAllLegalForms` -> bấm nút Run (Chạy).
 * 4. Cấp quyền Google Drive / Google Forms / Google Sheets khi Google hỏi (Advanced -> Go to ...).
 * 5. TẠO 1 LINK DUY NHẤT CHIA ĐỀ XOAY VÒNG CHO MỌI NGƯỜI:
 *    - Bấm nút màu xanh "Deploy" (Triển khai) góc trên phải -> "New deployment" (Tùy chọn triển khai mới).
 *    - Chọn loại: "Web app" (Ứng dụng web).
 *    - Execute as (Thực thi dưới tên): "Me" (Tôi).
 *    - Who has access (Người có quyền truy cập): "Anyone" (Bất kỳ ai).
 *    - Bấm "Deploy" -> Copy đúng 1 đường link Web app URL gửi cho cả nhóm!
 *    (Người 1 bấm -> tự mở Gói 01, Người 2 -> Gói 02, ..., Người 7 -> Gói 07, Người 8 -> quay lại Gói 01).
 *
 * SAU KHI MỌI NGƯỜI ĐIỀN XONG:
 * - Chọn hàm `exportAllResponsesToCsv` -> bấm Run để tự động xuất 1 file `google_forms_responses.csv`
 *   nằm trong thư mục `Vietnam_Legal_AI_Forms` trên Google Drive, tải về thả vào `data/human_review/` trên máy cá nhân.
 */

const PACKS_DATA = {packs_json};

const FORM_DESCRIPTION = [
  "Cảm ơn bạn đã hỗ trợ dự án nghiên cứu Vietnam Legal AI!",
  "",
  "HƯỚNG DẪN NHANH (chỉ mất 5-10 phút):",
  "1. KHÔNG bắt buộc trả lời hết tất cả các câu! Trong 12 tình huống dưới đây, bạn chỉ cần chọn 5-10 tình huống thấy gần gũi nhất và gõ câu hỏi (câu nào không thích cứ bỏ trống).",
  "2. Hãy đặt câu hỏi ngắn gọn (5-18 từ) đúng như cách bạn hay gõ hỏi Google/ChatGPT hoặc hỏi người quen (ví dụ: 'Quên mang bảo hiểm xe máy bị phạt bao nhiêu?', 'Bị trừ hết điểm bằng lái thì bao lâu được thi lại?').",
  "3. Không cần ghi số Điều/Khoản hay dùng từ ngữ quá hàn lâm.",
  "4. Ở Phần B (Đa điều luật), hãy thử đặt 1 câu hỏi chạm tới cả 2 ý được gợi ý."
].join("\\n");

function createAllLegalForms() {{
  const timestamp = Utilities.formatDate(new Date(), Session.getScriptTimeZone(), "yyyyMMdd_HHmm");
  const folderName = "Vietnam_Legal_AI_Forms_" + timestamp;
  const folder = DriveApp.createFolder(folderName);

  // Tạo 1 Google Sheet duy nhất gom câu trả lời của cả 7 Form (mỗi Form là 1 tab)
  const ss = SpreadsheetApp.create("Vietnam_Legal_AI_Responses_" + timestamp);
  const ssFile = DriveApp.getFileById(ss.getId());
  ssFile.moveTo(folder);

  // Lưu ID Spreadsheet vào Script Properties để hàm exportAllResponsesToCsv() tự tìm được
  PropertiesService.getScriptProperties().setProperty("RESPONSE_SHEET_ID", ss.getId());
  PropertiesService.getScriptProperties().setProperty("FORMS_FOLDER_ID", folder.getId());

  const formUrls = [];
  const linkLines = [
    "=== DANH SÁCH LINK GOOGLE FORMS — VIETNAM LEGAL AI ===",
    "Thư mục Drive: " + folderName,
    "Google Sheet tổng hợp câu trả lời: " + ss.getUrl(),
    ""
  ];

  PACKS_DATA.forEach(function(pack) {{
    const form = FormApp.create(pack.title);
    form.setDescription(FORM_DESCRIPTION);
    form.setCollectEmail(false);
    form.setAllowResponseEdits(true);
    form.setConfirmationMessage("Cảm ơn bạn đã đóng góp câu hỏi cho dự án Vietnam Legal AI!");

    // Di chuyển Form vào thư mục chung và gắn về Google Sheet tổng hợp
    DriveApp.getFileById(form.getId()).moveTo(folder);
    form.setDestination(FormApp.DestinationType.SPREADSHEET, ss.getId());

    // Câu 1: Tên hoặc biệt danh (không bắt buộc)
    form.addTextItem()
      .setTitle("Tên hoặc biệt danh của bạn (không bắt buộc — dùng để thống kê số người tham gia)")
      .setRequired(false);

    const singleItems = pack.items.filter(function(it) {{ return it.hop_type === "single_hop"; }});
    const multiItems = pack.items.filter(function(it) {{ return it.hop_type === "multi_hop"; }});

    if (singleItems.length > 0) {{
      form.addSectionHeaderItem()
        .setTitle("PHẦN A: Tình huống Đơn Điều luật (" + singleItems.length + " tình huống — chọn tùy ý)")
        .setHelpText("Đọc nhanh ý chính rồi gõ 1 câu hỏi đời thường như cách bạn hay hỏi ngoài đời. Bỏ trống nếu không muốn trả lời.");

      singleItems.forEach(function(it) {{
        const helpText = [
          "• Văn bản: " + it.law_and_articles,
          "• Ý chính: " + it.situation_summary,
          "• Chế tài / Hệ quả: " + it.penalty_info
        ].join("\\n");

        form.addParagraphTextItem()
          .setTitle("[" + it.topic_id + "] " + it.domain_label)
          .setHelpText(helpText)
          .setRequired(false);
      }});
    }}

    if (multiItems.length > 0) {{
      form.addSectionHeaderItem()
        .setTitle("PHẦN B: Tình huống Đa Điều luật (" + multiItems.length + " tình huống — hỏi kết hợp cả 2 ý)")
        .setHelpText("Hãy đặt 1 câu hỏi tình huống chạm tới cả 2 văn bản/ý dưới đây (ví dụ vừa hỏi có vi phạm không vừa hỏi phạt tiền hay đi tù). Bỏ trống nếu muốn bỏ qua.");

      multiItems.forEach(function(it) {{
        const helpText = [
          "• 2 Văn bản liên kết: " + it.law_and_articles,
          "• Tóm tắt 2 vế: " + it.situation_summary,
          "• Chế tài / Hệ quả: " + it.penalty_info
        ].join("\\n");

        form.addParagraphTextItem()
          .setTitle("[" + it.topic_id + "] " + it.domain_label + " (Đa điều luật)")
          .setHelpText(helpText)
          .setRequired(false);
      }});
    }}

    const pubUrl = form.getPublishedUrl();
    const editUrl = form.getEditUrl();
    formUrls.push(pubUrl);
    linkLines.push("Gói " + String(pack.pack_index).padStart(2, "0") + " (" + pack.pack_name + "):");
    linkLines.push("  - Link gửi bạn bè : " + pubUrl);
    linkLines.push("  - Link chỉnh sửa  : " + editUrl);
    linkLines.push("");
    Logger.log("[OK] %s -> %s", pack.pack_name, pubUrl);
  }});

  // Lưu danh sách 7 link Form và khởi tạo bộ đếm xoay vòng cho Web App Router `doGet()`
  const props = PropertiesService.getScriptProperties();
  props.setProperty("FORM_URLS_JSON", JSON.stringify(formUrls));
  props.setProperty("FORM_COUNTER", "0");

  // Lưu file form_links.txt ngay trong thư mục Drive
  folder.createFile("form_links.txt", linkLines.join("\\n"), MimeType.PLAIN_TEXT);
  Logger.log("=== HOÀN TẤT! Đã tạo %s Google Forms trong thư mục Drive: %s ===", PACKS_DATA.length, folderName);
  Logger.log("Xem bảng tổng hợp câu trả lời tại: %s", ss.getUrl());
  Logger.log("Bước tiếp theo: Bấm Deploy -> New deployment -> Web app (Anyone) để lấy 1 LINK DUY NHẤT tự chia xoay vòng 7 gói!");
}}

/**
 * Web App Router (1 link duy nhất cho tất cả cộng tác viên):
 * Tự động chia đề xoay vòng Round-Robin (Người 1 -> Gói 01, Người 2 -> Gói 02, ..., Người 7 -> Gói 07).
 * Dùng LockService đảm bảo 2 người bấm cùng 1 giây vẫn nhận 2 gói khác nhau.
 */
function doGet() {{
  const props = PropertiesService.getScriptProperties();
  const urlsJson = props.getProperty("FORM_URLS_JSON");
  if (!urlsJson) {{
    return HtmlService.createHtmlOutput(
      "<h3>Chưa khởi tạo Form</h3><p>Quản trị viên cần chạy hàm <code>createAllLegalForms()</code> trước.</p>"
    );
  }}

  const urls = JSON.parse(urlsJson);
  if (!urls || urls.length === 0) {{
    return HtmlService.createHtmlOutput("<h3>Danh sách Form đang trống.</h3>");
  }}

  const lock = LockService.getScriptLock();
  lock.waitLock(10000);
  let assignedIdx = 0;
  try {{
    const current = parseInt(props.getProperty("FORM_COUNTER") || "0", 10);
    assignedIdx = current % urls.length;
    props.setProperty("FORM_COUNTER", String(current + 1));
  }} finally {{
    lock.releaseLock();
  }}

  const targetUrl = urls[assignedIdx];
  const packNum = String(assignedIdx + 1).padStart(2, "0");
  const safeUrl = targetUrl.replace(/"/g, "&quot;");

  // Tự động nhảy ra khỏi iframe Apps Script (window.top) + kèm nút bấm dự phòng cho trình duyệt in-app (Zalo/Messenger)
  const html = [
    "<!DOCTYPE html><html><head><meta charset='utf-8'>",
    "<meta name='viewport' content='width=device-width, initial-scale=1'>",
    "<title>Đang mở Gói khảo sát " + packNum + "...</title>",
    "<style>body{{font-family:sans-serif;text-align:center;padding:48px 16px;color:#222}}a.btn{{display:inline-block;margin-top:16px;padding:12px 24px;background:#1a73e8;color:#fff;text-decoration:none;border-radius:8px;font-weight:600}}</style>",
    "<script>try{{window.top.location.replace(" + JSON.stringify(targetUrl) + ");}}catch(e){{window.location.replace(" + JSON.stringify(targetUrl) + ");}}</script>",
    "</head><body>",
    "<h2>Đang mở Gói câu hỏi số " + packNum + "...</h2>",
    "<p>Nếu trình duyệt không tự chuyển sau 2 giây, vui lòng bấm nút dưới đây:</p>",
    "<a class='btn' target='_top' href='" + safeUrl + "'>Mở Google Form (Gói " + packNum + ")</a>",
    "</body></html>"
  ].join("");

  return HtmlService.createHtmlOutput(html)
    .setTitle("Vietnam Legal AI — Gói " + packNum)
    .setXFrameOptionsMode(HtmlService.XFrameOptionsMode.ALLOWALL);
}}

/**
 * Chạy hàm này SAU KHI mọi người đã điền Form xong để gom toàn bộ câu trả lời từ tất cả các tab
 * thành đúng 1 file `google_forms_responses.csv` chuẩn UTF-8 đặt trong thư mục Drive.
 */
function exportAllResponsesToCsv() {{
  const props = PropertiesService.getScriptProperties();
  const ssId = props.getProperty("RESPONSE_SHEET_ID");
  const folderId = props.getProperty("FORMS_FOLDER_ID");
  if (!ssId) {{
    throw new Error("Chưa tìm thấy RESPONSE_SHEET_ID. Hãy chạy createAllLegalForms() trước.");
  }}

  const ss = SpreadsheetApp.openById(ssId);
  const folder = folderId ? DriveApp.getFolderById(folderId) : DriveApp.getRootFolder();
  const sheets = ss.getSheets();

  const outRows = [["topic_id", "your_question_1", "annotator_id", "timestamp", "source_sheet"]];
  const topicRegex = /^\\[([A-Z]{{2}}_(?:SH|MH)_\\d{{2}})\\]/;

  sheets.forEach(function(sh) {{
    const values = sh.getDataRange().getValues();
    if (values.length < 2) return;

    const headers = values[0];
    let annotatorCol = -1;
    const topicCols = [];

    for (let c = 0; c < headers.length; c++) {{
      const h = String(headers[c] || "").trim();
      if (h.indexOf("Tên hoặc biệt danh") !== -1) {{
        annotatorCol = c;
      }} else {{
        const m = h.match(topicRegex);
        if (m) {{
          topicCols.push({{ col: c, topicId: m[1] }});
        }}
      }}
    }}

    for (let r = 1; r < values.length; r++) {{
      const row = values[r];
      const ts = row[0] ? String(row[0]) : "";
      const annotator = (annotatorCol >= 0 && row[annotatorCol]) ? String(row[annotatorCol]).trim() : ("anon_" + sh.getName() + "_" + r);

      topicCols.forEach(function(tc) {{
        const ans = String(row[tc.col] || "").replace(/\\s+/g, " ").trim();
        if (ans.length > 0) {{
          outRows.push([tc.topicId, ans, annotator, ts, sh.getName()]);
        }}
      }});
    }}
  }});

  const csvContent = "\\uFEFF" + outRows.map(function(row) {{
    return row.map(function(cell) {{
      const s = String(cell).replace(/"/g, '""');
      return '"' + s + '"';
    }}).join(",");
  }}).join("\\n");

  const outName = "google_forms_responses.csv";
  const existing = folder.getFilesByName(outName);
  while (existing.hasNext()) {{
    existing.next().setTrashed(true);
  }}
  const file = folder.createFile(outName, csvContent, MimeType.CSV);
  Logger.log("=== ĐÃ XUẤT %s CÂU HỎI THẬT -> %s ===", outRows.length - 1, file.getUrl());
}}
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sinh file Google Apps Script (`create_google_forms.gs`) de tao tu dong 7 Google Forms"
    )
    p.add_argument(
        "--packs-dir",
        type=Path,
        default=DEFAULT_PACKS_DIR,
        help="Thu muc chua `pack_*.csv` (mac dinh: data/human_review/packs)",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUT_FILE,
        help="Duong dan file `.gs` dau ra (mac dinh: data/human_review/packs/create_google_forms.gs)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging()

    packs_dir = args.packs_dir if args.packs_dir.is_absolute() else (BASE_DIR / args.packs_dir)
    out_file = args.output if args.output.is_absolute() else (BASE_DIR / args.output)

    packs = load_packs(packs_dir)
    gs_code = render_apps_script(packs)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(gs_code, encoding="utf-8", newline="\n")

    total_items = sum(len(p["items"]) for p in packs)
    logger.info(
        "=== DA SINH GOOGLE APPS SCRIPT: %s (%d goi, %d tinh huong, %.1f KB) ===",
        out_file,
        len(packs),
        total_items,
        out_file.stat().st_size / 1024,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
