"""Original scientific plots generated from the frozen experiment evidence."""
from __future__ import annotations

import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from maskface.common import ROOT, json_dump

from .data import FOLDER as LFW_FOLDER
from .data import read_rows
from .final_protocol import FINAL, read, verify_seal
from .mixed import FOLDER
from .preview import restoration_preview

COLORS = {"B": "#697586", "A": "#2d78b7", "AT": "#a47ac2", "AR": "#d3992e", "ART": "#168c83"}
plt.rcParams.update({"font.size":14,"axes.labelsize":14,"legend.fontsize":12,"xtick.labelsize":11,"ytick.labelsize":11})


def occlusion_examples(destination):
    selected, people = [], set()
    for row in sorted(read_rows(), key=lambda r: r['original_id']):
        if row['split'] == 'validation' and row['person'] not in people:
            selected.append(row)
            people.add(row['person'])
        if len(selected) == 2:
            break
    canvas = Image.new('RGB', (1480, 460), 'white')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 21)
    small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 17)
    draw.text((16, 10), 'Nine fixed occlusion conditions | original detection-box area | validation examples', fill='black', font=font)
    evidence = []
    for row_index, row in enumerate(selected):
        source = LFW_FOLDER / 'evaluation/validation' / f"{row['original_id']}.npz"
        measurements = read(source.with_suffix('.json'))
        with np.load(source) as values:
            for level, pixels in enumerate(values['images']):
                x, y = 16 + 162 * level, 74 + row_index * 190
                if row_index == 0:
                    draw.text((x, y-28), f'{level*10}% target', fill='black', font=small)
                canvas.paste(Image.fromarray(pixels.transpose(1, 2, 0)).resize((144, 144)), (x, y))
                measured = measurements[level]['measured_bbox_rate'] * 100
                draw.text((x, y+148), f'{measured:.2f}% actual', fill='black', font=small)
        evidence.append({'original_id': row['original_id'], 'measurements': measurements})
    canvas.save(destination / 'occlusion_examples.png')
    json_dump(destination / 'occlusion_examples.json', {'selection': 'first two validation hashes from distinct identities; no model-score selection', 'examples': evidence})


def failure_gallery(records, destination):
    record = next(r for r in records if r["variant"] == "ART" and r["seed"] == 42)
    lfw_rows = [r for r in read_rows() if r["split"] == "test"]
    real_rows = read(FOLDER / "real_test_pairs.json")["rows"]
    selected = []
    with np.load(FINAL / "pair_scores/ART_s42.npz") as values:
        for domain, pairs, scores in [("Synthetic 50%", values["synthetic_pairs"], values["synthetic_scores"][5]),
                                      ("Real mask", values["real_pairs"], values["real_scores"])]:
            labels = pairs[:, 2]
            for error, condition, order in [
                ("False accept", (labels == 0) & (scores >= record["deployment_threshold"]), -scores),
                ("False reject", (labels == 1) & (scores < record["deployment_threshold"]), scores),
            ]:
                indices = np.flatnonzero(condition)
                if not len(indices):
                    selected.append({"domain": domain, "error": error, "exists": False})
                    continue
                i = int(indices[np.argmin(order[indices])])
                a, b, label = map(int, pairs[i])
                selected.append({"domain": domain, "error": error, "exists": True, "a": a, "b": b,
                                 "label": label, "score": float(scores[i]), "pair_index": i})
    canvas = Image.new("RGB", (1020, 80 + len(selected) * 248), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 21)
    draw.text((20, 15), "Identity verification errors | fixed ART seed 42 and validation threshold", fill="black", font=font)
    for i, case in enumerate(selected):
        y = 65 + i * 248
        if not case["exists"]:
            draw.text((20, y + 70), f"{case['domain']}: no {case['error'].lower()} under this threshold", fill="black", font=font)
            continue
        for column, index in enumerate([case["a"], case["b"]]):
            if case["domain"] == "Real mask":
                with Image.open(ROOT / real_rows[index]["image_path"]) as f:
                    picture = f.convert("RGB")
            else:
                with np.load(LFW_FOLDER / "evaluation/test" / f"{lfw_rows[index]['original_id']}.npz") as source:
                    picture = Image.fromarray(source["images"][0 if column == 0 else 5].transpose(1, 2, 0))
            canvas.paste(picture.resize((224, 224)), (20 + 240 * column, y))
        text = (f"{case['domain']}\n{case['error']}\nTrue identity: {'same' if case['label'] else 'different'}"
                f"\nCosine: {case['score']:.4f}\nThreshold: {record['deployment_threshold']:.4f}")
        draw.multiline_text((520, y + 12), text, fill="black", font=font, spacing=10)
    canvas.save(destination / "verification_failures.png")
    # A separate wide arrangement keeps the same cases readable on a slide.
    slide = Image.new('RGB', (1500, 560), 'white')
    slide_draw = ImageDraw.Draw(slide)
    slide_font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 24)
    column = 0
    absent = []
    for index, case in enumerate(selected):
        if not case['exists']:
            absent.append(f"{case['domain']}: no {case['error'].lower()} at the fixed threshold")
            continue
        x, source_y = column * 500, 65 + index * 248
        slide_draw.text((x+15, 12), case['domain'], fill='black', font=slide_font)
        slide_draw.text((x+15, 45), case['error'], fill='black', font=slide_font)
        for pair_column in range(2):
            source_x = 20 + 240 * pair_column
            slide.paste(canvas.crop((source_x, source_y, source_x+224, source_y+224)),
                        (x+15+240*pair_column, 92))
        details = (f"True identity: {'same' if case['label'] else 'different'}\n"
                   f"Cosine: {case['score']:.4f}\nThreshold: {record['deployment_threshold']:.4f}")
        slide_draw.multiline_text((x+15, 340), details, fill='black', font=slide_font, spacing=14)
        column += 1
    slide_draw.text((15, 510), '; '.join(absent), fill='#555555', font=slide_font)
    slide.save(destination / 'verification_failures_slide.png')
    json_dump(destination / "verification_failures.json", {"selection": "highest-score false accept and lowest-score false reject, synthetic 50% and real; all cases retained including absent categories", "cases": selected})


def architecture(destination):
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_axes([.02, .42, .96, .55])
    ax.axis("off")
    boxes = [(0.08, .66, "Input face\n112 × 112"), (.31, .66, "U-Net\nRGB + region"),
             (.56, .66, "Shared ResNet18\n+ layer4 CBAM"), (.84, .66, "512-D identity\nCosine verification"),
             (.56, .19, "Shared ResNet18\n+ layer4 CBAM"), (.84, .19, "Mask attribute\nAuxiliary BCE")]
    for x, y, label in boxes:
        ax.text(x, y, label, transform=ax.transAxes, ha="center", va="center", fontsize=12,
                bbox={"boxstyle": "round,pad=0.65", "facecolor": "#edf4f7", "edgecolor": "#577889"})
    for start, end in [((.16,.66),(.215,.66)),((.41,.66),(.465,.66)),((.66,.66),(.745,.66)),
                       ((.08,.55),(.08,.19)),((.08,.19),(.465,.19)),((.66,.19),(.745,.19))]:
        ax.annotate("", xy=end, xytext=start, xycoords="axes fraction", arrowprops={"arrowstyle": "->", "lw": 1.5})
    ax.text(.30,.24,"Original input",transform=ax.transAxes,ha="center",fontsize=12)
    ax.text(.56,.40,"Identical weights",transform=ax.transAxes,ha="center",fontsize=12,color="#168c83")
    detail = fig.add_axes([.02,.03,.96,.31])
    detail.axis("off")
    detail.text(.5,.99,"Single standard CBAM after layer4",ha="center",va="top",fontsize=14,color="#203e51")
    for x, label in [(0.06,"Feature F"),(.31,"Channel attention\nSpatial Avg/Max pooling\nShared MLP + sigmoid"),
                     (.66,"Spatial attention\nChannel Avg/Max pooling\n7×7 convolution + sigmoid"),(.94,"Output")]:
        detail.text(x,.52,label,ha="center",va="center",fontsize=11,
                    bbox={"boxstyle":"round,pad=0.55","facecolor":"#f3f7f8","edgecolor":"#577889"})
    for start,end in [(.12,.205),(.42,.54),(.78,.90)]:
        detail.annotate("",xy=(end,.52),xytext=(start,.52),arrowprops={"arrowstyle":"->","lw":1.3})
    detail.text(.5,.02,"F_c = M_c(F) ⊙ F      →      F_out = M_s(F_c) ⊙ F_c      |      sigmoid gates in [0, 1]",
                ha="center",va="bottom",fontsize=11)
    fig.savefig(destination / "architecture.png", dpi=180)
    plt.close(fig)
    with Image.open(destination/"architecture.png") as source:
        source.crop((0,0,source.width,round(source.height*.60))).save(destination/"architecture_slide.png")


def build_assets(directory):
    seal = verify_seal()
    destination = directory / "assets"
    destination.mkdir(parents=True, exist_ok=True)
    design = read(FINAL / "design.json")
    records = [read(FINAL / "evaluation" / f"{r['variant']}_s{r['seed']}.json") for r in seal["models"]]
    common = [r for r in records if r["seed"] in design["common_seeds"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for v, color in COLORS.items():
        group = [r for r in common if r["variant"] == v]
        for ax, metric, title in zip(axes, ["tar_at_far_001", "eer"], ["TAR at FAR ≤ 0.001 (%)", "EER (%)"]):
            values = 100 * np.array([[x[metric] for x in r["synthetic"]["levels"]] for r in group])
            ax.errorbar(np.arange(9)*10, values.mean(0), yerr=values.std(0,ddof=1), label=v, color=color,
                        marker="o", markersize=3, capsize=2, linewidth=1.4)
            ax.set(xlabel="Occlusion of original face box (%)", ylabel=title, xticks=np.arange(9)*10)
            ax.grid(alpha=.18)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(ncol=5, loc="upper center", bbox_to_anchor=(1.1, 1.19), frameon=False)
    fig.tight_layout()
    fig.savefig(destination / "occlusion_performance.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(11,3.8))
    for variant,color in COLORS.items():
        histories = [read((ROOT/r["checkpoint"]).parent/"history.json") for r in seal["models"]
                     if r["variant"]==variant and r["seed"] in design["common_seeds"]]
        for ax,kind in zip(axes,["training","validation"]):
            sequences=[]
            for history in histories:
                sequences.append({r["epoch"]:(r["components"]["arcface"] if kind=="training" else r["validation"]["mean_tar"]*100)
                                  for r in history if ("components" in r if kind=="training" else "validation" in r)})
            epochs=sorted(set.intersection(*(set(s) for s in sequences)))
            values=np.array([[s[e] for e in epochs] for s in sequences])
            mean,sd=values.mean(0),values.std(0,ddof=1)
            ax.plot(epochs,mean,label=variant,color=color,linewidth=1.4,marker='o',markersize=3)
            ax.fill_between(epochs,mean-sd,mean+sd,color=color,alpha=.10)
            ax.grid(alpha=.18)
            ax.spines[["top","right"]].set_visible(False)
            ax.set_xlabel("Comparison epoch")
            ax.set_xticks(epochs)
    axes[0].set_ylabel("Training ArcFace cross-entropy")
    axes[1].set_ylabel("Validation mean TAR (%)")
    axes[0].legend(ncol=5,frameon=False,fontsize=9)
    fig.tight_layout()
    fig.savefig(destination/"training_curves.png",dpi=180)
    plt.close(fig)
    record = next(r for r in common if r["variant"] == "ART" and r["seed"] == 42)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    for ax, domain in zip(axes, ["synthetic", "real"]):
        matrix = np.array(record[domain]["attribute"]["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues", vmin=0)
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, str(count), ha="center", va="center", color="white" if count > matrix.max()/2 else "black")
        ax.set(title=domain.capitalize(), xlabel="Predicted", ylabel="True", xticks=[0,1],yticks=[0,1],
               xticklabels=["Unmasked","Masked"],yticklabels=["Unmasked","Masked"])
    fig.tight_layout()
    fig.savefig(destination / "attribute_confusion.png", dpi=180)
    plt.close(fig)
    target = next(r for r in seal["models"] if r["variant"] == "ART" and r["seed"] == 42)
    preview = restoration_preview(target["arguments"]["name"], count=3)
    shutil.copy2(preview, destination / "restoration_examples.png")
    shutil.copy2(preview.with_suffix(".json"), destination / "restoration_examples.json")
    with Image.open(preview) as source:
        slide = Image.new("RGB",(236*5,280),"white")
        for j,column in enumerate([0,3,4,5,6]):
            slide.paste(source.crop((column*236,0,(column+1)*236,280)),(j*236,0))
        slide.save(destination/"restoration_slide.png")
    failure_gallery(records, destination)
    architecture(destination)
    occlusion_examples(destination)
    return destination
