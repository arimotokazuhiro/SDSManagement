#!/usr/bin/env python3
"""SDS(安全データシート)PDF ヘッダー抽出ツール.

ローカルフォルダ内の SDS PDF から、ヘッダー部の
  - 製品名 (product_name)
  - メーカー名 (manufacturer_name)
  - 作成日 (creation_date)
  - 改訂日 (revision_date)
を Claude の PDF 入力 + 構造化出力で抽出し、改訂日が 5 年より古いものに
フラグを立てて CSV に出力する。

大量(数千〜)ファイルを安価に処理するため Batch API(料金 50%オフ)を使う。
1 ページ目だけを送ることでトークン量を抑える(ヘッダー項目は通常 1 ページ目にある)。

使い方:
    export ANTHROPIC_API_KEY=sk-ant-...
    python sds_ocr.py /path/to/pdf_folder -o result.csv

主なオプション:
    --model     使用モデル(既定: claude-opus-4-8。安価にするなら
                claude-sonnet-4-6 / claude-haiku-4-5)
    --pages     各 PDF から送るページ数(既定: 1)
    --chunk     1 バッチあたりのファイル数(既定: 500)
    -o/--output 出力 CSV パス(既定: sds_result.csv)

途中で中断しても、出力 CSV に既にあるファイルはスキップして再開できる。
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import os
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from dateutil.relativedelta import relativedelta
from pypdf import PdfReader, PdfWriter

# 法令上の見直し周期(年)。これより古い改訂日にはフラグを立てる。
REVIEW_PERIOD_YEARS = 5

# 抽出する 4 項目を強制する JSON スキーマ。日付は ISO 8601(YYYY-MM-DD)、
# 見つからない場合は null を返させる。
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "product_name": {
            "type": ["string", "null"],
            "description": "製品名 / 商品名。見つからなければ null。",
        },
        "manufacturer_name": {
            "type": ["string", "null"],
            "description": "メーカー名 / 会社名 / 供給者名。見つからなければ null。",
        },
        "creation_date": {
            "type": ["string", "null"],
            "description": "作成日。ISO 8601 形式 (YYYY-MM-DD)。"
            "和暦や YYYY/MM/DD などは西暦の YYYY-MM-DD に変換する。見つからなければ null。",
        },
        "revision_date": {
            "type": ["string", "null"],
            "description": "改訂日 / 改定日 / 最終改訂日。ISO 8601 形式 (YYYY-MM-DD)。"
            "和暦や YYYY/MM/DD などは西暦の YYYY-MM-DD に変換する。見つからなければ null。",
        },
    },
    "required": [
        "product_name",
        "manufacturer_name",
        "creation_date",
        "revision_date",
    ],
    "additionalProperties": False,
}

PROMPT = (
    "これは SDS(安全データシート / Safety Data Sheet)の PDF です。"
    "ヘッダーおよび第1章(製品及び会社情報)から、製品名・メーカー名(会社名)・"
    "作成日・改訂日を抽出してください。日付は西暦の ISO 8601 形式 (YYYY-MM-DD) に"
    "変換してください(和暦・YYYY年MM月DD日・YYYY/MM/DD などはすべて変換)。"
    "該当項目が存在しない場合は null にしてください。"
)

CSV_FIELDS = [
    "file",
    "product_name",
    "manufacturer_name",
    "creation_date",
    "revision_date",
    "years_elapsed",
    "elapsed_text",
    "needs_review",
    "status",
]


@dataclass
class PendingItem:
    custom_id: str
    path: Path


def find_pdfs(folder: Path) -> list[Path]:
    """フォルダ配下(サブフォルダ含む)の PDF を列挙する。"""
    return sorted(p for p in folder.rglob("*.pdf") if p.is_file())


def extract_first_pages(path: Path, n_pages: int) -> bytes:
    """PDF の先頭 n_pages ページだけを抜き出した PDF バイト列を返す。

    全ページ送ると 16 章ぶんのトークンがかかるため、ヘッダー項目のある
    先頭ページのみを送ってコストを抑える。
    """
    reader = PdfReader(str(path))
    writer = PdfWriter()
    for page in reader.pages[: max(1, n_pages)]:
        writer.add_page(page)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def build_request(item: PendingItem, pdf_bytes: bytes, model: str) -> Request:
    """1 ファイルぶんの Batch リクエストを構築する(構造化出力付き)。"""
    pdf_b64 = base64.standard_b64encode(pdf_bytes).decode("utf-8")
    return Request(
        custom_id=item.custom_id,
        params=MessageCreateParamsNonStreaming(
            model=model,
            max_tokens=1024,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": pdf_b64,
                            },
                        },
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ],
            output_config={
                "format": {
                    "type": "json_schema",
                    "schema": OUTPUT_SCHEMA,
                }
            },
        ),
    )


def parse_date(value: str | None) -> date | None:
    """ISO 日付文字列を date に変換。失敗・null は None。"""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).date()
    except ValueError:
        # 念のため YYYY-MM だけ等にも軽く対応
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m", "%Y"):
            try:
                return datetime.strptime(value, fmt).date()
            except ValueError:
                continue
    return None


def elapsed_info(revision: date | None, today: date) -> tuple[str, str, str]:
    """改訂日からの経過を計算する。

    Returns: (years_elapsed, elapsed_text, needs_review)
    """
    if revision is None:
        # 改訂日が取れない場合も要確認扱いにしておく。
        return "", "改訂日不明", "要確認(改訂日不明)"

    delta = relativedelta(today, revision)
    total_years = (today - revision).days / 365.25
    elapsed_text = f"{delta.years}年{delta.months}か月経過"
    needs_review = "要見直し" if total_years > REVIEW_PERIOD_YEARS else ""
    return f"{total_years:.1f}", elapsed_text, needs_review


def load_done_files(output_path: Path) -> set[str]:
    """既存 CSV から処理済みファイルパスを読み込む(再開用)。"""
    if not output_path.exists():
        return set()
    done: set[str] = set()
    with output_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("file"):
                done.add(row["file"])
    return done


def chunks(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def process_chunk(
    client: anthropic.Anthropic,
    pdfs: list[Path],
    model: str,
    n_pages: int,
    writer: csv.DictWriter,
    poll_interval: int,
) -> None:
    """1 チャンク分を Batch API で処理し、結果を CSV に追記する。"""
    requests: list[Request] = []
    id_to_path: dict[str, Path] = {}

    for idx, path in enumerate(pdfs):
        custom_id = f"req-{idx}"
        try:
            pdf_bytes = extract_first_pages(path, n_pages)
        except Exception as e:  # 壊れた PDF 等
            writer.writerow(
                {"file": str(path), "status": f"PDF読み込みエラー: {e}"}
            )
            continue
        requests.append(build_request(PendingItem(custom_id, path), pdf_bytes, model))
        id_to_path[custom_id] = path

    if not requests:
        return

    batch = client.messages.batches.create(requests=requests)
    print(f"  バッチ作成: {batch.id}（{len(requests)} 件）")

    while True:
        batch = client.messages.batches.retrieve(batch.id)
        if batch.processing_status == "ended":
            break
        print(
            f"  処理中... status={batch.processing_status} "
            f"処理中件数={batch.request_counts.processing}",
            flush=True,
        )
        time.sleep(poll_interval)

    today = date.today()
    for result in client.messages.batches.results(batch.id):
        path = id_to_path.get(result.custom_id)
        if path is None:
            continue
        row = {f: "" for f in CSV_FIELDS}
        row["file"] = str(path)

        if result.result.type != "succeeded":
            row["status"] = f"APIエラー: {result.result.type}"
            writer.writerow(row)
            continue

        msg = result.result.message
        text = next((b.text for b in msg.content if b.type == "text"), "")
        try:
            import json

            data = json.loads(text)
        except (ValueError, TypeError):
            row["status"] = "JSON解析失敗"
            writer.writerow(row)
            continue

        revision = parse_date(data.get("revision_date"))
        years, elapsed_text, needs_review = elapsed_info(revision, today)

        row.update(
            {
                "product_name": data.get("product_name") or "",
                "manufacturer_name": data.get("manufacturer_name") or "",
                "creation_date": data.get("creation_date") or "",
                "revision_date": data.get("revision_date") or "",
                "years_elapsed": years,
                "elapsed_text": elapsed_text,
                "needs_review": needs_review,
                "status": "OK",
            }
        )
        writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(description="SDS PDF ヘッダー抽出ツール")
    parser.add_argument("folder", type=Path, help="PDF が入ったフォルダ")
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("sds_result.csv"),
        help="出力 CSV パス(既定: sds_result.csv)",
    )
    parser.add_argument(
        "--model", default="claude-opus-4-8",
        help="使用モデル(既定: claude-opus-4-8。安価にするなら "
        "claude-sonnet-4-6 / claude-haiku-4-5)",
    )
    parser.add_argument(
        "--pages", type=int, default=1,
        help="各 PDF から送るページ数(既定: 1)",
    )
    parser.add_argument(
        "--chunk", type=int, default=500,
        help="1 バッチあたりのファイル数(既定: 500)",
    )
    parser.add_argument(
        "--poll-interval", type=int, default=30,
        help="バッチ状態の確認間隔(秒、既定: 30)",
    )
    args = parser.parse_args()

    if not args.folder.is_dir():
        print(f"フォルダが見つかりません: {args.folder}", file=sys.stderr)
        return 1
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("環境変数 ANTHROPIC_API_KEY が設定されていません。", file=sys.stderr)
        return 1

    all_pdfs = find_pdfs(args.folder)
    if not all_pdfs:
        print("PDF が見つかりませんでした。", file=sys.stderr)
        return 1

    done = load_done_files(args.output)
    todo = [p for p in all_pdfs if str(p) not in done]
    print(
        f"PDF 合計 {len(all_pdfs)} 件 / 処理済み {len(done)} 件 / "
        f"今回処理 {len(todo)} 件"
    )
    if not todo:
        print("すべて処理済みです。")
        return 0

    client = anthropic.Anthropic()
    write_header = not args.output.exists()
    with args.output.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()

        for i, chunk in enumerate(chunks(todo, args.chunk), start=1):
            n_chunks = (len(todo) + args.chunk - 1) // args.chunk
            print(f"[チャンク {i}/{n_chunks}] {len(chunk)} 件")
            process_chunk(
                client, chunk, args.model, args.pages, writer, args.poll_interval
            )
            f.flush()

    print(f"完了。結果: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
