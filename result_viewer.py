from __future__ import annotations

import argparse
import csv
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk

from constants import EMOJIS, FEATURE_NAMES
from prototypes import P as CURRENT_P


def parse_args():
    p = argparse.ArgumentParser(description="최적화 결과를 5쌍씩 확인하는 GUI")
    p.add_argument("--summary", default="batch_results/summary.csv")
    p.add_argument("--labels", default="labels.csv")
    p.add_argument("--dataset", required=True)
    p.add_argument("--emoji-dir", default="assets/emojis")
    p.add_argument("--prototype", default="prototype_training/prototype_matrix_optimized.npy")
    p.add_argument("--only-mismatch", action="store_true")
    return p.parse_args()


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rms_distances(x: np.ndarray, p: np.ndarray):
    diff = p - x[None, :]
    return np.sqrt(np.mean(diff * diff, axis=1))


class ResultViewer:
    PAGE_SIZE = 5

    def __init__(self, root, summary_path, labels_path, dataset_dir, emoji_dir,
                 prototype_path, only_mismatch):
        self.root = root
        self.dataset_dir = dataset_dir
        self.emoji_dir = emoji_dir
        self.page = 0

        summary = read_csv(summary_path)
        label_rows = read_csv(labels_path) if labels_path.exists() else []
        label_map = {
            (r["subject_id"], r["image_name"]): r.get("target_emoji", "").strip()
            for r in label_rows
        }

        if prototype_path.exists():
            self.p = np.load(prototype_path).astype(np.float32)
            self.prototype_source = str(prototype_path)
        else:
            self.p = np.asarray(CURRENT_P, dtype=np.float32)
            self.prototype_source = "현재 prototypes.py"

        self.items = []
        cols = [f"ft_corrected_{name}" for name in FEATURE_NAMES]

        for row in summary:
            x = np.array([float(row[c]) for c in cols], dtype=np.float32)
            d = rms_distances(x, self.p)
            order = np.argsort(d)

            pred_idx = int(order[0])
            target = label_map.get((row["subject_id"], row["image_name"]), "")
            pred = EMOJIS[pred_idx]

            item = {
                "subject_id": row["subject_id"],
                "image_name": row["image_name"],
                "true_label": row.get("true_label", ""),
                "target": target,
                "pred": pred,
                "pred_idx": pred_idx,
                "d1": float(d[pred_idx]),
                "top3": [EMOJIS[int(i)] for i in order[:3]],
                "correct": (target == pred) if target else None,
            }

            if only_mismatch and item["correct"] is not False:
                continue
            self.items.append(item)

        root.title("Emoji Matching Result Viewer")
        root.geometry("1120x900")
        root.minsize(880, 700)

        self.header_var = tk.StringVar()
        ttk.Label(root, textvariable=self.header_var, font=("", 13, "bold"),
                  padding=10).pack(fill="x")

        self.container = ttk.Frame(root, padding=(10, 0, 10, 0))
        self.container.pack(fill="both", expand=True)

        nav = ttk.Frame(root, padding=10)
        nav.pack(fill="x")
        ttk.Button(nav, text="← 이전 5개", command=self.prev_page).pack(side="left")
        ttk.Button(nav, text="다음 5개 →", command=self.next_page).pack(side="right")

        self.render()

    def load_photo(self, path: Path, max_size=(340, 135)):
        if not path.exists():
            return None
        img = Image.open(path).convert("RGB")
        img.thumbnail(max_size, Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(img)

    def load_emoji(self, idx: int, max_size=(84, 84)):
        path = self.emoji_dir / f"{idx + 1:02d}.png"
        if not path.exists():
            return None
        img = Image.open(path).convert("RGBA")
        img.thumbnail(max_size, Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(img)

    def clear(self):
        for child in self.container.winfo_children():
            child.destroy()

    def render(self):
        self.clear()
        start = self.page * self.PAGE_SIZE
        end = min(start + self.PAGE_SIZE, len(self.items))

        total_pages = max(1, (len(self.items) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        self.header_var.set(
            f"{start + 1 if self.items else 0}-{end} / {len(self.items)}  "
            f"· 페이지 {self.page + 1}/{total_pages}  "
            f"· Prototype: {self.prototype_source}"
        )

        self.image_refs = []
        self.emoji_refs = []

        for local_i, item in enumerate(self.items[start:end]):
            card = ttk.Frame(self.container, padding=8, relief="ridge")
            card.pack(fill="x", pady=4)

            photo_path = self.dataset_dir / Path(item["subject_id"]) / item["image_name"]
            photo = self.load_photo(photo_path)
            self.image_refs.append(photo)

            if photo is not None:
                ttk.Label(card, image=photo).grid(row=0, column=0, rowspan=3, padx=(0, 12))
            else:
                ttk.Label(card, text=f"이미지 없음\n{photo_path}",
                          width=38).grid(row=0, column=0, rowspan=3, padx=(0, 12))

            emoji_img = self.load_emoji(item["pred_idx"])
            self.emoji_refs.append(emoji_img)

            if emoji_img is not None:
                ttk.Label(card, image=emoji_img).grid(row=0, column=1, rowspan=3, padx=12)
            else:
                ttk.Label(card, text=item["pred"], font=("", 44)).grid(
                    row=0, column=1, rowspan=3, padx=12
                )

            status = ""
            if item["correct"] is True:
                status = "✓ 정답 일치"
            elif item["correct"] is False:
                status = "✗ 정답 불일치"
            else:
                status = "정답 라벨 없음"

            ttk.Label(
                card,
                text=f"{item['subject_id']} / {item['image_name']}   [{item['true_label']}]",
                font=("", 11, "bold")
            ).grid(row=0, column=2, sticky="w")

            ttk.Label(
                card,
                text=f"예측: {item['pred']}    정답: {item['target'] or '-'}    {status}"
            ).grid(row=1, column=2, sticky="w")

            ttk.Label(
                card,
                text=f"D1={item['d1']:.4f}    Top-3: {'  '.join(item['top3'])}"
            ).grid(row=2, column=2, sticky="w")

            card.columnconfigure(2, weight=1)

    def prev_page(self):
        self.page = max(0, self.page - 1)
        self.render()

    def next_page(self):
        max_page = max(0, (len(self.items) - 1) // self.PAGE_SIZE)
        self.page = min(max_page, self.page + 1)
        self.render()


def main():
    args = parse_args()

    root = tk.Tk()
    ResultViewer(
        root=root,
        summary_path=Path(args.summary),
        labels_path=Path(args.labels),
        dataset_dir=Path(args.dataset),
        emoji_dir=Path(args.emoji_dir),
        prototype_path=Path(args.prototype),
        only_mismatch=args.only_mismatch,
    )
    root.mainloop()


if __name__ == "__main__":
    main()
